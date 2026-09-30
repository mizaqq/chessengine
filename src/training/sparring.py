"""Sparring boards: the learner against a strength-limited engine (change sparring-boards, 2026-09-29).

The value-drop probe (experiments/probe-attacks/outcome.md) found that against the lenient pool
opponents a gift costs nothing: the advantage of gift moves equals that of safe moves, because the
opponent takes the piece but cannot convert it. Against Stockfish at its lowest limited level the
gifts are charged. On these boards the opponent's move comes from the engine (AlphaStar's exploiter
idea, Vinyals et al. 2019); the learner never searches, and engine moves are never training targets:
they carry `learner=False` and leave the batch and the self-imitation buffer like pool opponents' plies.
"""
import random
from typing import Dict, Sequence

import chess
import chess.engine
import torch

WHITE, BLACK = 1, 0
LOWEST_ELO, HIGHEST_ELO = 1320, 3190      # Stockfish UCI_Elo range (src/search.h, Skill)


class SparringBoards:
    def __init__(self, board_ids: Sequence[int], elo: int = 1320, movetime: float = 0.02,
                 engine: str = "stockfish", seed: int = 0):
        self.board_ids = list(board_ids)
        self.elo = int(max(LOWEST_ELO, min(HIGHEST_ELO, int(elo))))
        self.movetime = float(movetime)
        if self.movetime <= 0:
            raise ValueError("sparring_movetime must be > 0")
        self._rng = random.Random(seed)
        self._colour: Dict[int, int] = {}
        self.engine = chess.engine.SimpleEngine.popen_uci(engine)
        self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": self.elo})
        self.redraw(self.board_ids)

    def redraw(self, done_ids) -> None:
        for i in done_ids:
            if i in self.board_ids:
                self._colour[i] = self._rng.choice((WHITE, BLACK))

    def learner_colour(self, i: int) -> int:
        return self._colour[i]

    def learner_mask(self, players: torch.Tensor) -> torch.Tensor:
        """True where the side to move is the learner (all non-sparring boards are True)."""
        mask = torch.ones(len(players), dtype=torch.bool)
        for i in self.board_ids:
            mask[i] = int(players[i]) == self._colour[i]
        return mask

    def engine_actions(self, envs, players: torch.Tensor) -> Dict[int, int]:
        """Engine move (OpenSpiel action id) on every sparring board where the engine is to move."""
        out = {}
        for i in self.board_ids:
            if int(players[i]) == self._colour[i]:
                continue
            env = envs.envs[i]
            board = chess.Board(env.env.get_state.to_string())
            move = self.engine.play(board, chess.engine.Limit(time=self.movetime)).move
            ids = env.actions_for_uci([move.uci()])
            if not ids:
                raise RuntimeError(f"engine move {move.uci()} not in OpenSpiel actions at {board.fen()}")
            out[i] = next(iter(ids))
        return out

    def close(self) -> None:
        try:
            self.engine.quit()
        except Exception:
            pass
