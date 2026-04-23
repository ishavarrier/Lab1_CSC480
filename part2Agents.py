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
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return -100000   # dead = terrible

        wizard_loc = wizard_locs[0]

        if isinstance(state.tile_grid[wizard_loc.row][wizard_loc.col], Portal):
            return 100000    # portal = best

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

        danger_penalty = 0
        if nearest_goblin == 1:
            danger_penalty = 100
        elif nearest_goblin == 2:
            danger_penalty = 25

        return -10 * portal_dist + 8 * nearest_goblin - danger_penalty


class WizardMiniMax(ReasoningWizard):
    max_depth: int = 2

    def __init__(self, initial_state: GameState):
        self._position_history = []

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

        danger_penalty = 0
        if nearest_goblin == 0:
            danger_penalty = 100000
        elif nearest_goblin == 1:
            danger_penalty = 100
        elif nearest_goblin == 2:
            danger_penalty = 25

        crystal_bonus = state.score * 20

        repeat_penalty = 0
        for i, past_loc in enumerate(reversed(self._position_history)):
            if wizard_loc == past_loc:
                repeat_penalty += 15 / (i + 1)

        return -10 * portal_dist + 8 * nearest_goblin + crystal_bonus - danger_penalty - repeat_penalty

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
        return best_action if best_action is not None else WizardMoves.STAY

    def minimax(self, state: GameState, depth: int):
        if depth == 0 or self.is_terminal(state):
            return self.evaluation(state), None

        active = state.get_active_entity()
        successors = self.get_successors(state)

        if isinstance(active, Wizard):  # MAX player
            best_score = float('-inf')
            best_action = None

            prev_loc = None
            if len(self._position_history) >= 2:
                prev_loc = self._position_history[-2]

            for action, next_state in successors:
                score, _ = self.minimax(next_state, depth - 1)

                next_wizard_locs = next_state.get_all_entity_locations(Wizard)
                if next_wizard_locs:
                    next_wizard_loc = next_wizard_locs[0]

                    # light penalty for stepping back to previous square
                    if prev_loc is not None and next_wizard_loc == prev_loc:
                        score -= 25

                # light penalty for staying still
                if action == WizardMoves.STAY:
                    score -= 15

                if (
                    score > best_score
                    or (
                        score == best_score
                        and best_action == WizardMoves.STAY
                        and action != WizardMoves.STAY
                    )
                ):
                    best_score = score
                    best_action = action

            return best_score, best_action

        else:  # Goblin = MIN player
            best_score = float('inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.minimax(next_state, depth)
                if score < best_score:
                    best_score = score
                    best_action = action
            return best_score, best_action


class WizardAlphaBeta(ReasoningWizard):
    max_depth: int = 2

    def __init__(self, initial_state: GameState):
        self._position_history = []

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

        danger_penalty = 0
        if nearest_goblin == 0:
            danger_penalty = 100000
        elif nearest_goblin == 1:
            danger_penalty = 100
        elif nearest_goblin == 2:
            danger_penalty = 25

        crystal_bonus = state.score * 10

        repeat_penalty = 0
        for i, past_loc in enumerate(reversed(self._position_history)):
            if wizard_loc == past_loc:
                repeat_penalty += 15 / (i + 1)

        return -10 * portal_dist + 8 * nearest_goblin + crystal_bonus - danger_penalty - repeat_penalty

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
        return best_action if best_action is not None else WizardMoves.STAY

    def alpha_beta_minimax(self, state: GameState, depth: int, alpha: float = float('-inf'), beta: float = float('inf')):
        if depth == 0 or self.is_terminal(state):
            return self.evaluation(state), None

        active = state.get_active_entity()
        successors = list(self.get_successors(state))
        if isinstance(active, Wizard):
            successors.sort(key=lambda x: self.evaluation(x[1]), reverse=True)
        else:
            successors.sort(key=lambda x: self.evaluation(x[1]))

        if isinstance(active, Wizard):  # MAX player
            best_score = float('-inf')
            best_action = None

            prev_loc = None
            if len(self._position_history) >= 2:
                prev_loc = self._position_history[-2]

            for action, next_state in successors:
                score, _ = self.alpha_beta_minimax(next_state, depth - 1, alpha, beta)

                next_wizard_locs = next_state.get_all_entity_locations(Wizard)
                if next_wizard_locs:
                    next_wizard_loc = next_wizard_locs[0]

                    # light penalty for going back to previous square
                    if prev_loc is not None and next_wizard_loc == prev_loc:
                        score -= 25

                # light penalty for staying still
                if action == WizardMoves.STAY:
                    score -= 15

                if (
                    score > best_score
                    or (
                        score == best_score
                        and best_action == WizardMoves.STAY
                        and action != WizardMoves.STAY
                    )
                ):
                    best_score = score
                    best_action = action

                alpha = max(alpha, best_score)
                if alpha >= beta:
                    break
            return best_score, best_action

        else:  # Goblin = MIN player
            best_score = float('inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.alpha_beta_minimax(next_state, depth, alpha, beta)
                if score < best_score:
                    best_score = score
                    best_action = action
                beta = min(beta, best_score)
                if beta <= alpha:  # prune: wizard already has something better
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
