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
        #the reason why included the random is because when two locations were the same distance from the portal, 
        #it oscillated between those two places
        return dist  # tiny nudge breaks ties
    
class WizardMiniMax(ReasoningWizard):
    max_depth: int = 2

    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return float('-inf')

        wizard_loc = wizard_locs[0]
        portal_loc = state.get_all_tile_locations(Portal)[0]
        crystal_locs = state.get_all_entity_locations(Crystal)
        goblin_locs = state.get_all_entity_locations(Goblin)

        portal_dist = abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col)
        nearest_crystal = 0 if not crystal_locs else min(
            abs(wizard_loc.row - c.row) + abs(wizard_loc.col - c.col)
            for c in crystal_locs
        )

        if goblin_locs:
            nearest_goblin = min(
                abs(wizard_loc.row - g.row) + abs(wizard_loc.col - g.col)
                for g in goblin_locs
            )
        else:
            nearest_goblin = 100

        return -portal_dist - 0.1 * nearest_crystal + 2 * nearest_goblin 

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
        _, best_action = self.minimax(state, self.max_depth)
        return best_action


    def minimax(self, state: GameState, depth: int):
        if depth == 0 or self.is_terminal(state):
            return self.evaluation(state), None
        
        active = state.get_active_entity()
        successors = GameTransitions.get_successors(state)
        self.nodes_expanded += 1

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

    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return float('-inf')

        wizard_loc = wizard_locs[0]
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

        return -portal_dist + 2 * nearest_goblin + random.uniform(0, 0.01)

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
        _, best_action = self.alpha_beta_minimax(state, self.max_depth)
        return best_action


    def alpha_beta_minimax(self, state: GameState, depth: int, alpha: float = float('-inf'), beta: float = float('inf')):
        if depth == 0 or self.is_terminal(state):
            return self.evaluation(state), None

        active = state.get_active_entity()
        successors = GameTransitions.get_successors(state)
        self.nodes_expanded += 1

        if isinstance(active, Wizard):  # MAX player
            #this is comparing alpha to beta, breaking if alpha is greater than beta
            bestAlphaScore = float('-inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.alpha_beta_minimax(next_state, depth - 1, alpha, beta)
                if score > bestAlphaScore:
                    bestAlphaScore = score
                    best_action = action
                alpha = max(alpha, bestAlphaScore)
                if bestAlphaScore >= beta:   # the goblin would never allow this as a minimizerr
                    break
            return bestAlphaScore, best_action
    
        else:  # this is taking care of the minimum value -> breaking if alpha is greater than beta again
            bestMinScore = float('inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.alpha_beta_minimax(next_state, depth, alpha, beta)
                if score < bestMinScore:
                    bestMinScore = score
                    best_action = action
                beta = min(beta, bestMinScore)
                if bestMinScore <= alpha:  # wizard already has something better
                    break
            return bestMinScore, best_action
        


class WizardExpectimax(ReasoningWizard):
    max_depth: int = 2

    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if len(wizard_locs) == 0:
            return float('-inf')  # wizard is dead, worst possible
        portal_locs = state.get_all_tile_locations(Portal)
        wizard_loc = wizard_locs[0]
        portal_loc = portal_locs[0]
        return -(abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col))

    def is_terminal(self, state: GameState) -> bool:
        wizard_locs = state.get_all_entity_locations(Wizard)
        #if the wizard is dead, we reached terminal
        if len(wizard_locs) == 0:
            return True
        wizard_loc = wizard_locs[0]
        #if the wizard has reached a portal - game is also over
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
        successors = GameTransitions.get_successors(state)
        self.nodes_expanded += 1

        if isinstance(active, Wizard):  # MAX player
            #this is comparing alpha to beta, breaking if alpha is greater than beta
            bestAlphaScore = float('-inf')
            best_action = None
            for action, next_state in successors:
                score, _ = self.expectimax(next_state, depth - 1)
                if score > bestAlphaScore:
                    bestAlphaScore = score
                    best_action = action
            return bestAlphaScore, best_action

        else:  # CHANCE node — average all goblin outcomes
            total = 0
            for action, next_state in successors:
                score, _ = self.expectimax(next_state, depth - 1)
                total += score
            avg_score = total / len(successors)
            return avg_score, None  # chance nodes don't pick an action
