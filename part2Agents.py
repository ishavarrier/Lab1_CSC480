import random

from model import (
    Location,
    Portal,
    Wizard,
    Goblin,
    Crystal,
    WizardMoves,
    GoblinMoves,
    GameAction,
    GameState,
    GameTransitions
)
from agents import ReasoningWizard
from dataclasses import dataclass


class WizardGreedy(ReasoningWizard):
    def evaluation(self, state: GameState) -> float:
        portal_locs = state.get_all_tile_locations(Portal)
        wizard_loc = state.active_entity_location
        portal_loc = portal_locs[0]
        dist = -(abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col))
        # small random tiebreaker so we don't oscillate between equidistant cells
        return dist + random.uniform(0, 0.01)


class WizardMiniMax(ReasoningWizard):
    max_depth: int = 2
    _position_history: list = []  # tracks real wizard positions across turns

    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return -100000

        wizard_loc = wizard_locs[0]
        if isinstance(state.tile_grid[wizard_loc.row][wizard_loc.col], Portal):
            return 100000

        portal_loc = state.get_all_tile_locations(Portal)[0]
        goblin_locs = state.get_all_entity_locations(Goblin)

        portal_dist = abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col)

        if goblin_locs:
            nearest_goblin = min(
                abs(wizard_loc.row - g.row) + abs(wizard_loc.col - g.col)
                for g in goblin_locs
            )
        else:
            nearest_goblin = 100

        # penalize recently visited positions to break oscillation
        repeat_penalty = 0
        for i, past_loc in enumerate(reversed(self._position_history)):
            if wizard_loc == past_loc:
                repeat_penalty += 30 / (i + 1)

        return -portal_dist * 10 + nearest_goblin * 6 - repeat_penalty

    def is_terminal(self, state: GameState) -> bool:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return True

        wizard_loc = wizard_locs[0]
        if isinstance(state.tile_grid[wizard_loc.row][wizard_loc.col], Portal):
            return True

        return False

    def react(self, state: GameState) -> WizardMoves:
        self.nodes_expanded = 0
        # record the wizard's current real position before deciding
        wizard_locs = state.get_all_entity_locations(Wizard)
        if wizard_locs:
            self._position_history.append(wizard_locs[0])
            if len(self._position_history) > 6:
                self._position_history.pop(0)
        _, best_action = self.minimax(state, self.max_depth)
        return best_action

    def minimax(self, state: GameState, depth: int):
        if depth == 0 or self.is_terminal(state):
            return self.evaluation(state), None

        active = state.get_active_entity()
        successors = self.get_successors(state)

        if isinstance(active, Wizard):  # MAX player
            best_score = float('-inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.minimax(next_state, depth - 1)
                if score > best_score:
                    best_score = score
                    best_action = action
            return best_score, best_action

        else:  # Goblin = MIN player
            best_score = float('inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.minimax(next_state, depth - 1)
                if score < best_score:
                    best_score = score
                    best_action = action
            return best_score, best_action


class WizardAlphaBeta(ReasoningWizard):
    max_depth: int = 2
    _position_history: list = []  # tracks real wizard positions across turns

    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return -100000

        wizard_loc = wizard_locs[0]
        if isinstance(state.tile_grid[wizard_loc.row][wizard_loc.col], Portal):
            return 100000

        portal_loc = state.get_all_tile_locations(Portal)[0]
        goblin_locs = state.get_all_entity_locations(Goblin)

        portal_dist = abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col)

        if goblin_locs:
            nearest_goblin = min(
                abs(wizard_loc.row - g.row) + abs(wizard_loc.col - g.col)
                for g in goblin_locs
            )
        else:
            nearest_goblin = 100

        crystal_locs = state.get_all_entity_locations(Crystal)
        crystal_bonus = len(crystal_locs) * -5  # fewer remaining = better

        # penalize recently visited positions to break oscillation
        repeat_penalty = 0
        for i, past_loc in enumerate(reversed(self._position_history)):
            if wizard_loc == past_loc:
                repeat_penalty += 30 / (i + 1)

        return -portal_dist * 10 + nearest_goblin * 6 + crystal_bonus - repeat_penalty

    def is_terminal(self, state: GameState) -> bool:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return True

        wizard_loc = wizard_locs[0]
        if isinstance(state.tile_grid[wizard_loc.row][wizard_loc.col], Portal):
            return True

        return False

    def react(self, state: GameState) -> WizardMoves:
        self.nodes_expanded = 0
        # record the wizard's current real position before deciding
        wizard_locs = state.get_all_entity_locations(Wizard)
        if wizard_locs:
            self._position_history.append(wizard_locs[0])
            if len(self._position_history) > 6:
                self._position_history.pop(0)
        _, best_action = self.alpha_beta_minimax(state, self.max_depth)
        return best_action

    def alpha_beta_minimax(self, state: GameState, depth: int, alpha: float = float('-inf'), beta: float = float('inf')):
        if depth == 0 or self.is_terminal(state):
            return self.evaluation(state), None

        active = state.get_active_entity()
        successors = self.get_successors(state)

        if isinstance(active, Wizard):  # MAX player
            best_score = float('-inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.alpha_beta_minimax(next_state, depth - 1, alpha, beta)
                if score > best_score:
                    best_score = score
                    best_action = action
                alpha = max(alpha, best_score)
                if best_score >= beta:  # prune: goblin would never allow this
                    break
            return best_score, best_action

        else:  # Goblin = MIN player
            best_score = float('inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.alpha_beta_minimax(next_state, depth - 1, alpha, beta)
                if score < best_score:
                    best_score = score
                    best_action = action
                beta = min(beta, best_score)
                if best_score <= alpha:  # prune: wizard already has something better
                    break
            return best_score, best_action


class WizardExpectimax(ReasoningWizard):
    max_depth: int = 2

    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return -100000  # wizard is dead, worst possible
        portal_locs = state.get_all_tile_locations(Portal)
        wizard_loc = wizard_locs[0]
        portal_loc = portal_locs[0]

        if isinstance(state.tile_grid[wizard_loc.row][wizard_loc.col], Portal):
            return 100000

        portal_dist = abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col)
        goblin_locs = state.get_all_entity_locations(Goblin)

        if goblin_locs:
            nearest_goblin = min(
                abs(wizard_loc.row - g.row) + abs(wizard_loc.col - g.col)
                for g in goblin_locs
            )
        else:
            nearest_goblin = 100

        return -portal_dist * 10 + nearest_goblin * 6

    def is_terminal(self, state: GameState) -> bool:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return True
        wizard_loc = wizard_locs[0]
        if isinstance(state.tile_grid[wizard_loc.row][wizard_loc.col], Portal):
            return True
        return False

    def react(self, state: GameState) -> WizardMoves:
        self.nodes_expanded = 0
        _, best_action = self.expectimax(state, self.max_depth)
        return best_action

    def expectimax(self, state: GameState, depth: int):
        if depth == 0 or self.is_terminal(state):
            return self.evaluation(state), None

        active = state.get_active_entity()
        successors = self.get_successors(state)

        if isinstance(active, Wizard):  # MAX player
            best_score = float('-inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.expectimax(next_state, depth - 1)
                if score > best_score:
                    best_score = score
                    best_action = action
            return best_score, best_action

        else:  # CHANCE node — average all goblin outcomes
            total = 0
            for action, next_state in successors:
                score, _ = self.expectimax(next_state, depth - 1)
                total += score
            avg_score = total / len(successors)
            return avg_score, None  # chance nodes don't pick an action
