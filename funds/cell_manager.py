"""
Cell Division Manager (R14)

Automatic capital splitting for reduced market impact slippage.
When a cell's capital exceeds a threshold, it divides into two independent
cells — each with its own PaperPortfolio, PositionExecutor, and Drift sub-account.

Signal flow: indicators run ONCE per fund → signal dispatched to ALL cells →
each cell sizes independently via its own Kelly calculation.

R14 simulation data:
  $250 single cell: ~2,430% ROI, 8.8% cost
  2x $250 (split):  ~2,441% ROI, 8.3% cost  (+0.5%)
  Advantage grows with capital. At $5k, 20x$250 saves ~15% in costs.

Persistence: logs/cell_state_{fund}.json — survives restarts.
"""

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional

from funds.position_manager import PositionManager, Position
from funds.paper_portfolio import PaperPortfolio
from trading.position_executor import PositionExecutor

logger = logging.getLogger(__name__)

LOGS_DIR = os.path.join(os.path.dirname(__file__), "../logs")


@dataclass
class Cell:
    """A single trading cell — independent capital pool + executor."""
    cell_id: int
    fund: str
    sub_account_id: int
    generation: int = 0
    parent_cell_id: Optional[int] = None
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    # Runtime objects (not serialized)
    paper: Optional[PaperPortfolio] = field(default=None, repr=False)
    executor: Optional[PositionExecutor] = field(default=None, repr=False)
    live_paper: Optional[PaperPortfolio] = field(default=None, repr=False)
    live_executor: Optional[PositionExecutor] = field(default=None, repr=False)

    def to_state(self) -> dict:
        """Serializable state for persistence."""
        return {
            "cell_id": self.cell_id,
            "fund": self.fund,
            "sub_account_id": self.sub_account_id,
            "generation": self.generation,
            "parent_cell_id": self.parent_cell_id,
            "created_at": self.created_at,
            "paper_balance": self.paper.virtual_balance if self.paper else 0.0,
            "live_paper_balance": self.live_paper.virtual_balance if self.live_paper else 0.0,
        }


class FundCellManager:
    """
    Manages cell division for a single fund (scalper or longterm).

    Signal-once, execute-many: the bot runs indicators once, then this
    manager dispatches the signal to all cells. Each cell sizes from
    its own capital pool.
    """

    def __init__(
        self,
        fund: str,
        drift_client,
        position_manager: PositionManager,
        trailing_tp_config: Optional[dict],
        mode: str,
        starting_capital: float,
        division_threshold: float = 250.0,
        max_cells: int = 4,
        cell_sub_accounts: list[int] = None,
        live_drift_client=None,
        live_starting_capital: float = 50.0,
    ):
        self.fund = fund
        self.drift_client = drift_client
        self.position_manager = position_manager
        self.trailing_tp_config = trailing_tp_config
        self.mode = mode
        self.starting_capital = starting_capital
        self.division_threshold = division_threshold
        self.max_cells = max_cells
        # Ordered list of Drift sub-account IDs for cells.
        # Drift requires sequential IDs (0,1,2,3...) — can't skip.
        # Scalper skips sub-account 2 (reserved for lending vault).
        self.cell_sub_accounts = cell_sub_accounts or list(range(max_cells))
        self.live_drift_client = live_drift_client
        self.live_starting_capital = live_starting_capital

        self.cells: list[Cell] = []
        self._state_file = os.path.join(LOGS_DIR, f"cell_state_{fund}.json")
        os.makedirs(LOGS_DIR, exist_ok=True)

        # Try to restore from saved state, otherwise create cell 0
        if not self._load_state():
            self._create_initial_cell()

        logger.info(
            "[CellMgr|%s] Initialized: %d cell(s), threshold=$%.0f, max=%d, subs=%s",
            self.fund, len(self.cells), self.division_threshold,
            self.max_cells, self.cell_sub_accounts,
        )

    # ─── Cell creation ────────────────────────────────────────────────────────

    def _create_initial_cell(self):
        """Create the first cell (cell 0) with full starting capital."""
        cell = self._make_cell(
            cell_id=0,
            sub_account_id=self.cell_sub_accounts[0],
            paper_capital=self.starting_capital,
            live_capital=self.live_starting_capital,
            generation=0,
            parent_cell_id=None,
        )
        self.cells.append(cell)
        self._save_state()

    def _make_cell(
        self,
        cell_id: int,
        sub_account_id: int,
        paper_capital: float,
        live_capital: float,
        generation: int,
        parent_cell_id: Optional[int],
    ) -> Cell:
        """Build a Cell with its own PaperPortfolio + PositionExecutor."""
        paper = PaperPortfolio(
            fund=self.fund,
            position_manager=self.position_manager,
            starting_capital=paper_capital,
            mode="paper",
        )

        executor = PositionExecutor(
            drift_client=self.drift_client,
            position_manager=self.position_manager,
            paper_portfolio=paper,
            fund=self.fund,
            mode="paper",
            trailing_tp_config=self.trailing_tp_config,
            sub_account_id=sub_account_id,
            cell_id=cell_id,
        )

        live_paper = None
        live_executor = None
        if self.mode in ("live", "dual") and self.live_drift_client:
            live_paper = PaperPortfolio(
                fund=self.fund,
                position_manager=self.position_manager,
                starting_capital=live_capital,
                mode="live",
            )
            live_executor = PositionExecutor(
                drift_client=self.live_drift_client,
                position_manager=self.position_manager,
                paper_portfolio=live_paper,
                fund=self.fund,
                mode="live",
                trailing_tp_config=self.trailing_tp_config,
                sub_account_id=sub_account_id,
                cell_id=cell_id,
            )

        return Cell(
            cell_id=cell_id,
            fund=self.fund,
            sub_account_id=sub_account_id,
            generation=generation,
            parent_cell_id=parent_cell_id,
            paper=paper,
            executor=executor,
            live_paper=live_paper,
            live_executor=live_executor,
        )

    # ─── Signal dispatch (execute-many) ───────────────────────────────────────

    async def dispatch_signal(
        self,
        direction: str,
        current_price: float,
        leverage: int,
        tp_pct: float,
        sl_pct: float,
        timeout_minutes: int,
        composite_score: float = None,
        signal_label: str = None,
        composite_confidence: float = None,
        kelly_size_fn=None,
    ) -> list[Position]:
        """
        Dispatch a signal to all cells. Each cell sizes independently.

        kelly_size_fn: callable(available_capital) -> capital_to_deploy
            If None, each cell deploys a fixed fraction of its capital.
        """
        opened = []

        for idx, cell in enumerate(self.cells):
            # Stagger RPC calls between cells to avoid rate limiting
            if idx > 0:
                await asyncio.sleep(0.5)

            # Paper mode position
            capital = self._size_for_cell(cell.paper, kelly_size_fn)
            if capital and capital > 0:
                pos = await cell.executor.open_position(
                    direction=direction,
                    capital=capital,
                    leverage=leverage,
                    entry_price=current_price,
                    tp_pct=tp_pct,
                    sl_pct=sl_pct,
                    timeout_minutes=timeout_minutes,
                    composite_score=composite_score,
                    signal_label=signal_label,
                    composite_confidence=composite_confidence,
                )
                if pos:
                    opened.append(pos)

            # Live mode position (dual mode) — delay before live call too
            if cell.live_executor and cell.live_paper:
                await asyncio.sleep(0.5)
                live_capital = self._size_for_cell(cell.live_paper, kelly_size_fn)
                if live_capital and live_capital > 0:
                    pos = await cell.live_executor.open_position(
                        direction=direction,
                        capital=live_capital,
                        leverage=leverage,
                        entry_price=current_price,
                        tp_pct=tp_pct,
                        sl_pct=sl_pct,
                        timeout_minutes=timeout_minutes,
                        composite_score=composite_score,
                        signal_label=signal_label,
                        composite_confidence=composite_confidence,
                    )
                    if pos:
                        opened.append(pos)

        if opened:
            logger.info(
                "[CellMgr|%s] Dispatched %s → %d positions across %d cells",
                self.fund, direction, len(opened), len(self.cells),
            )
        return opened

    def _size_for_cell(self, paper: PaperPortfolio, kelly_size_fn=None) -> Optional[float]:
        """Compute position size for a cell using kelly_size_fn or default 20%."""
        available = paper.available_capital
        if available < 1.0:
            return None
        if kelly_size_fn:
            return kelly_size_fn(available)
        # Default: 20% of available (matches existing half-Kelly cap)
        return round(available * 0.20, 2)

    # ─── Position checking ────────────────────────────────────────────────────

    async def check_all_positions(self, current_price: float) -> list[dict]:
        """Check positions across all cells for SL/TP/trailing/timeout."""
        all_events = []
        for idx, cell in enumerate(self.cells):
            if idx > 0:
                await asyncio.sleep(0.3)
            events = await cell.executor.check_positions(current_price)
            all_events.extend(events)
            if cell.live_executor:
                await asyncio.sleep(0.3)
                live_events = await cell.live_executor.check_positions(current_price)
                all_events.extend(live_events)
        return all_events

    # ─── PnL consumption ─────────────────────────────────────────────────────

    def consume_all_pnl_events(self) -> list[tuple]:
        """Collect PnL events from all cells. Returns list of (cell, event) tuples."""
        results = []
        for cell in self.cells:
            for evt in cell.executor.consume_pnl_events():
                results.append((cell, evt))
            if cell.live_executor:
                for evt in cell.live_executor.consume_pnl_events():
                    results.append((cell, evt))
        return results

    # ─── Cell division ────────────────────────────────────────────────────────

    async def check_division(self) -> Optional[Cell]:
        """
        Check if any cell qualifies for division.
        Criteria: capital > threshold AND 0 open positions AND total cells < max.
        """
        if len(self.cells) >= self.max_cells:
            return None

        for cell in self.cells:
            if not cell.paper:
                continue
            capital = cell.paper.virtual_balance
            open_count = cell.executor.active_count() if cell.executor else 0

            # Only divide when no open positions (safe to split capital)
            if capital > self.division_threshold and open_count == 0:
                logger.info(
                    "[CellMgr|%s] Cell %d qualifies for division: $%.2f > $%.0f, 0 open",
                    self.fund, cell.cell_id, capital, self.division_threshold,
                )
                return await self._execute_division(cell)

        return None

    async def _execute_division(self, parent: Cell) -> Cell:
        """
        Split parent cell 50/50. Creates a new cell with half the capital.
        Live mode: withdraw USDC from parent sub-account → deposit into new sub-account.
        """
        new_cell_id = max(c.cell_id for c in self.cells) + 1
        # Pick next available sub-account from the pre-assigned list
        cell_index = len(self.cells)
        if cell_index >= len(self.cell_sub_accounts):
            raise RuntimeError(f"No more sub-accounts available for {self.fund} (have {len(self.cell_sub_accounts)})")
        new_sub_account = self.cell_sub_accounts[cell_index]

        # Halve parent paper capital
        half_paper = round(parent.paper.virtual_balance / 2, 4)
        parent.paper.virtual_balance = half_paper

        # Halve parent live capital if applicable
        half_live = 0.0
        if parent.live_paper:
            half_live = round(parent.live_paper.virtual_balance / 2, 4)
            parent.live_paper.virtual_balance = half_live

        # Live mode: transfer USDC on-chain
        if self.mode in ("live", "dual") and self.live_drift_client and half_live > 0:
            try:
                # Ensure sub-account exists on-chain (lazy creation — only pays SOL if new)
                ok = await self.live_drift_client.ensure_sub_account(new_sub_account)
                if not ok:
                    raise RuntimeError(f"Failed to create sub-account {new_sub_account}")
                # Withdraw from parent sub-account
                await self.live_drift_client.withdraw_usdc(
                    half_live, sub_account_id=parent.sub_account_id
                )
                # Deposit into new sub-account
                await self.live_drift_client.deposit_usdc(
                    half_live, sub_account_id=new_sub_account
                )
                logger.info(
                    "[CellMgr|%s] Live division: $%.2f from sub_%d → sub_%d",
                    self.fund, half_live, parent.sub_account_id, new_sub_account,
                )
            except Exception as e:
                # Rollback: return capital to parent
                logger.error(
                    "[CellMgr|%s] Live division failed, rolling back: %s",
                    self.fund, e,
                )
                parent.live_paper.virtual_balance += half_live
                half_live = 0.0

        # Create new cell
        new_cell = self._make_cell(
            cell_id=new_cell_id,
            sub_account_id=new_sub_account,
            paper_capital=half_paper,
            live_capital=half_live,
            generation=parent.generation + 1,
            parent_cell_id=parent.cell_id,
        )
        self.cells.append(new_cell)
        self._save_state()

        logger.info(
            "[CellMgr|%s] Division complete: cell %d ($%.2f) → cell %d ($%.2f) + cell %d ($%.2f)",
            self.fund, parent.cell_id, parent.paper.virtual_balance,
            parent.cell_id, half_paper, new_cell_id, half_paper,
        )
        return new_cell

    # ─── Active position helpers ──────────────────────────────────────────────

    @property
    def total_active_positions(self) -> int:
        """Total open positions across all cells."""
        count = 0
        for cell in self.cells:
            if cell.executor:
                count += cell.executor.active_count()
            if cell.live_executor:
                count += cell.live_executor.active_count()
        return count

    @property
    def total_paper_balance(self) -> float:
        """Total paper capital across all cells."""
        return sum(c.paper.virtual_balance for c in self.cells if c.paper)

    @property
    def total_live_balance(self) -> float:
        """Total live capital across all cells."""
        return sum(c.live_paper.virtual_balance for c in self.cells if c.live_paper)

    # ─── Close all (emergency) ────────────────────────────────────────────────

    async def close_all(self, current_price: float) -> int:
        """Emergency close all positions across all cells."""
        count = 0
        for cell in self.cells:
            if cell.executor:
                count += await cell.executor.close_all(current_price)
            if cell.live_executor:
                count += await cell.live_executor.close_all(current_price)
        return count

    # ─── Persistence ──────────────────────────────────────────────────────────

    def _save_state(self):
        """Persist cell state to JSON."""
        state = {
            "fund": self.fund,
            "division_threshold": self.division_threshold,
            "max_cells": self.max_cells,
            "cell_sub_accounts": self.cell_sub_accounts,
            "saved_at": datetime.utcnow().isoformat(),
            "cells": [c.to_state() for c in self.cells],
        }
        try:
            with open(self._state_file, "w") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.error("[CellMgr|%s] Failed to save state: %s", self.fund, e)

    def _load_state(self) -> bool:
        """Restore cells from saved state. Returns True if state was loaded."""
        if not os.path.exists(self._state_file):
            return False
        try:
            with open(self._state_file, "r") as f:
                state = json.load(f)

            saved_cells = state.get("cells", [])
            if not saved_cells:
                return False

            self.cells = []
            for cs in saved_cells:
                cell = self._make_cell(
                    cell_id=cs["cell_id"],
                    sub_account_id=cs["sub_account_id"],
                    paper_capital=cs.get("paper_balance", self.starting_capital),
                    live_capital=cs.get("live_paper_balance", self.live_starting_capital),
                    generation=cs.get("generation", 0),
                    parent_cell_id=cs.get("parent_cell_id"),
                )
                cell.created_at = cs.get("created_at", "")
                self.cells.append(cell)

            logger.info(
                "[CellMgr|%s] Restored %d cells from state",
                self.fund, len(self.cells),
            )
            return True

        except Exception as e:
            logger.error("[CellMgr|%s] Failed to load state: %s", self.fund, e)
            return False

    # ─── Status (dashboard) ───────────────────────────────────────────────────

    def status(self) -> dict:
        """Dashboard-ready status dict."""
        cells_info = []
        for cell in self.cells:
            info = {
                "cell_id": cell.cell_id,
                "sub_account_id": cell.sub_account_id,
                "generation": cell.generation,
                "parent_cell_id": cell.parent_cell_id,
                "created_at": cell.created_at,
                "paper_balance": round(cell.paper.virtual_balance, 4) if cell.paper else 0,
                "paper_active": cell.executor.active_count() if cell.executor else 0,
                "division_eligible": (
                    cell.paper.virtual_balance > self.division_threshold
                    and (cell.executor.active_count() == 0 if cell.executor else True)
                    and len(self.cells) < self.max_cells
                ) if cell.paper else False,
            }
            if cell.live_paper:
                info["live_balance"] = round(cell.live_paper.virtual_balance, 4)
                info["live_active"] = cell.live_executor.active_count() if cell.live_executor else 0
            cells_info.append(info)

        return {
            "fund": self.fund,
            "total_cells": len(self.cells),
            "max_cells": self.max_cells,
            "division_threshold": self.division_threshold,
            "cell_sub_accounts": self.cell_sub_accounts,
            "total_paper_balance": round(self.total_paper_balance, 4),
            "total_live_balance": round(self.total_live_balance, 4),
            "total_active_positions": self.total_active_positions,
            "cells": cells_info,
        }
