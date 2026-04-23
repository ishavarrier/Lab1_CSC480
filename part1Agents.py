from model import (
    Location,
    Portal,
    EmptyEntity,
    Wizard,
    Goblin,
    Crystal,
    WizardMoves,
    GoblinMoves,
    GameAction,
    GameState,
)
from agents import WizardSearchAgent
import heapq
from dataclasses import dataclass


class WizardDFS(WizardSearchAgent):
    @dataclass(eq=True, frozen=True, order=True)
    class SearchState:
        wizard_loc: Location
        portal_loc: Location

    paths: dict[SearchState, list[WizardMoves]] = {}
    search_stack: list[SearchState] = []
    initial_game_state: GameState

    def search_to_game(self, search_state: SearchState) -> GameState:
        initial_wizard_loc = self.initial_game_state.active_entity_location
        initial_wizard = self.initial_game_state.get_active_entity()

        new_game_state = (
            self.initial_game_state.replace_entity(
                initial_wizard_loc.row, initial_wizard_loc.col, EmptyEntity()
            )
            .replace_entity(
                search_state.wizard_loc.row, search_state.wizard_loc.col, initial_wizard
            )
            .replace_active_entity_location(search_state.wizard_loc)
        )

        return new_game_state

    def game_to_search(self, game_state: GameState) -> SearchState:
        wizard_loc = game_state.active_entity_location
        portal_loc = game_state.get_all_tile_locations(Portal)[0]
        return self.SearchState(wizard_loc, portal_loc)

    def __init__(self, initial_state: GameState):
        self.start_search(initial_state)

    def start_search(self, game_state: GameState):
        self.initial_game_state = game_state

        initial_search_state = self.game_to_search(game_state)
        self.paths = {}
        self.paths[initial_search_state] = []
        self.search_stack = [initial_search_state]

    def is_goal(self, state: SearchState) -> bool:
        return state.wizard_loc == state.portal_loc

    def next_search_expansion(self) -> GameState | None:
        if not self.search_stack:
                return None
        next_state = self.search_stack.pop()
        if self.is_goal(next_state):
            self.plan = list(reversed(self.paths[next_state]))
            return None

        return self.search_to_game(next_state)
      
    def process_search_expansion(
        self, source: GameState, target: GameState, action: WizardMoves
    ) -> None:
        
        source_search_state = self.game_to_search(source)
        target_search_state = self.game_to_search(target)

        if target_search_state in self.paths:
            return
    
        self.paths[target_search_state] = self.paths[source_search_state] + [action]
        self.search_stack.append(target_search_state)



class WizardBFS(WizardSearchAgent):
    @dataclass(eq=True, frozen=True, order=True)
    class SearchState:
        wizard_loc: Location
        portal_loc: Location

    paths: dict[SearchState, list[WizardMoves]] = {}
    search_stack: list[SearchState] = []
    initial_game_state: GameState

    def search_to_game(self, search_state: SearchState) -> GameState:
        initial_wizard_loc = self.initial_game_state.active_entity_location
        initial_wizard = self.initial_game_state.get_active_entity()

        new_game_state = (
            self.initial_game_state.replace_entity(
                initial_wizard_loc.row, initial_wizard_loc.col, EmptyEntity()
            )
            .replace_entity(
                search_state.wizard_loc.row, search_state.wizard_loc.col, initial_wizard
            )
            .replace_active_entity_location(search_state.wizard_loc)
        )

        return new_game_state

    def game_to_search(self, game_state: GameState) -> SearchState:
        wizard_loc = game_state.active_entity_location
        portal_loc = game_state.get_all_tile_locations(Portal)[0]
        return self.SearchState(wizard_loc, portal_loc)

    def __init__(self, initial_state: GameState):
        self.start_search(initial_state)

    def start_search(self, game_state: GameState):
        self.initial_game_state = game_state

        initial_search_state = self.game_to_search(game_state)
        self.paths = {}
        self.paths[initial_search_state] = []
        self.search_stack = [initial_search_state]

    def is_goal(self, state: SearchState) -> bool:
        return state.wizard_loc == state.portal_loc

    def next_search_expansion(self) -> GameState | None:
        #the search_stack will now act as a queue - why we pop from the beginning
        if not self.search_stack:
                return None
        next_state = self.search_stack.pop(0)
        if self.is_goal(next_state):
            self.plan = list(reversed(self.paths[next_state]))
            return None
        return self.search_to_game(next_state)

    def process_search_expansion(
        self, source: GameState, target: GameState, action: WizardMoves
    ) -> None:
        source_search_state = self.game_to_search(source)
        target_search_state = self.game_to_search(target)

        if target_search_state in self.paths:
            return
    
        self.paths[target_search_state] = self.paths[source_search_state] + [action]
        self.search_stack.append(target_search_state)


class WizardAstar(WizardSearchAgent):
    @dataclass(eq=True, frozen=True, order=True)
    class SearchState:
        wizard_loc: Location
        portal_loc: Location

    paths: dict[SearchState, tuple[float, list[WizardMoves]]] = {}
    search_pq: list[tuple[float, SearchState]] = []
    initial_game_state: GameState

    def search_to_game(self, search_state: SearchState) -> GameState:
        initial_wizard_loc = self.initial_game_state.active_entity_location
        initial_wizard = self.initial_game_state.get_active_entity()

        new_game_state = (
            self.initial_game_state.replace_entity(
                initial_wizard_loc.row, initial_wizard_loc.col, EmptyEntity()
            )
            .replace_entity(
                search_state.wizard_loc.row, search_state.wizard_loc.col, initial_wizard
            )
            .replace_active_entity_location(search_state.wizard_loc)
        )

        return new_game_state

    def game_to_search(self, game_state: GameState) -> SearchState:
        wizard_loc = game_state.active_entity_location
        portal_loc = game_state.get_all_tile_locations(Portal)[0]
        return self.SearchState(wizard_loc, portal_loc)

    def __init__(self, initial_state: GameState):
        self.start_search(initial_state)

    def start_search(self, game_state: GameState):
        self.initial_game_state = game_state

        initial_search_state = self.game_to_search(game_state)
        self.paths = {}
        self.paths[initial_search_state] = 0, []
        self.search_pq = [(0, initial_search_state)]
        self.closed = set()

    def is_goal(self, state: SearchState) -> bool:
        return state.wizard_loc == state.portal_loc

    def cost(self, source: GameState, target: GameState, action: WizardMoves) -> float:
        return 1

    def heuristic(self, target: GameState) -> float:
        #use the manhattan distance as heuristic 
        target_search_state = self.game_to_search(target)
        x1, y1 = target_search_state.wizard_loc.row, target_search_state.wizard_loc.col
        x2, y2 = target_search_state.portal_loc.row, target_search_state.portal_loc.col
        return abs(x2 - x1) + abs(y2 - y1)

    def next_search_expansion(self) -> GameState | None:
        while self.search_pq:
            next_cost, next_state = heapq.heappop(self.search_pq)
            
            if next_state in self.closed:
                continue

            self.closed.add(next_state)

            if self.is_goal(next_state):
                self.plan = list(reversed(self.paths[next_state][1]))
                return None

            return self.search_to_game(next_state)
        return None

    def process_search_expansion(
        self, source: GameState, target: GameState, action: WizardMoves
    ) -> None:
        source_search_state = self.game_to_search(source)
        target_search_state = self.game_to_search(target)

        if target_search_state in self.closed:  # Don't reopen closed states
            return
        
        source_cost, source_moves = self.paths[source_search_state]
        new_cost = source_cost + self.cost(source, target, action)

        if target_search_state in self.paths:
            existing_cost, _ = self.paths[target_search_state]
            if new_cost >= existing_cost:  # only skip if not cheaper
                return
        
        self.paths[target_search_state] = (new_cost, source_moves + [action])
        h = self.heuristic(target)
        heapq.heappush(self.search_pq, (new_cost + h, target_search_state))



class CrystalSearchWizard(WizardSearchAgent):
    @dataclass(eq=True, frozen=True, order=True)
    class SearchState:
        wizard_loc: Location
        portal_loc: Location
        crystals_collected: int  # bitmask

    paths: dict[SearchState, tuple[float, list[WizardMoves]]] = {}
    search_pq: list[tuple[float, SearchState]] = []
    initial_game_state: GameState

    #when taking in the searchstate -> Gamestate, we also remove crystals that have been collected
    def search_to_game(self, search_state: SearchState) -> GameState:
        initial_wizard_loc = self.initial_game_state.active_entity_location
        initial_wizard = self.initial_game_state.get_active_entity()

        new_game_state = (
            self.initial_game_state.replace_entity(
                initial_wizard_loc.row, initial_wizard_loc.col, EmptyEntity()
            )
            .replace_entity(
                search_state.wizard_loc.row, search_state.wizard_loc.col, initial_wizard
            )
            .replace_active_entity_location(search_state.wizard_loc)
        )

        for loc, bit in self.crystal_index.items():
            if search_state.crystals_collected & (1 << bit):
                if loc != search_state.wizard_loc:  # don't overwrite the wizard!
                    new_game_state = new_game_state.replace_entity(loc.row, loc.col, EmptyEntity())

        return new_game_state


    def game_to_search(self, game_state: GameState) -> SearchState:
        #rather than calculating the missing crystals each time, we did that at the start
        wizard_loc = game_state.active_entity_location

        collected = 0
        for loc, bit in self.crystal_index.items():
            if not isinstance(game_state.entity_grid[loc.row][loc.col], Crystal):
                collected |= (1 << bit)

        return self.SearchState(
            wizard_loc=wizard_loc,
            portal_loc=self.portal_loc,
            crystals_collected=collected
        )
    
    def __init__(self, initial_state: GameState):
        self.start_search(initial_state)

    def start_search(self, game_state: GameState):
        #original stuff from A* algorithm
        self.initial_game_state = game_state

        # 1. Find all crystal locations and assign each an index
        crystal_locs = game_state.get_all_entity_locations(Crystal)
        self.crystal_index = {loc: i for i, loc in enumerate(crystal_locs)}

        # 3. Full bitmask = all 1s, one per crystal
        self.full_mask = (1 << len(crystal_locs)) - 1
        
        # create the original Search State with the bitmask
        
        self.portal_loc = game_state.get_all_tile_locations(Portal)[0]  # set FIRST
        initial_search_state = self.game_to_search(game_state)  

        self.paths = {}
        self.paths[initial_search_state] = 0, []
        self.search_pq = [(0, initial_search_state)]
        self.closed = set()
    
    def is_goal(self, state: SearchState) -> bool:
        return state.crystals_collected == self.full_mask and state.wizard_loc == self.portal_loc

    def next_search_expansion(self) -> GameState | None:
        while self.search_pq:
            next_cost, next_state = heapq.heappop(self.search_pq)
            
            if next_state in self.closed:
                continue

            self.closed.add(next_state)

            if self.is_goal(next_state):
                self.plan = list(reversed(self.paths[next_state][1]))
                return None

            return self.search_to_game(next_state)
        return None

    def cost(self, source: GameState, target: GameState, action: WizardMoves) -> float:
        return 1

    def manhattan(self, a: Location, b: Location) -> float:
        return abs(a.row - b.row) + abs(a.col - b.col)
    
    def heuristic(self, state: SearchState) -> float:
        remaining = [loc for loc, bit in self.crystal_index.items() 
                 if not (state.crystals_collected & (1 << bit))]
    
        if not remaining:
            return self.manhattan(state.wizard_loc, self.portal_loc)
        
        to_nearest = min(self.manhattan(state.wizard_loc, c) for c in remaining)
        to_portal = min(self.manhattan(c, self.portal_loc) for c in remaining)
        
        return to_nearest + to_portal

    def process_search_expansion(self, source: GameState, target: GameState, action: WizardMoves) -> None:
        source_search_state = self.game_to_search(source)
        target_loc = target.active_entity_location  # get location directly from GameState
        
        # inherit source bitmask and update it
        new_mask = source_search_state.crystals_collected
        if target_loc in self.crystal_index:
            bit = self.crystal_index[target_loc]
            new_mask |= (1 << bit)
        
        # build target state directly - DON'T call game_to_search on target
        target_search_state = self.SearchState(
            wizard_loc=target_loc,
            portal_loc=self.portal_loc,
            crystals_collected=new_mask
        )

        if target_search_state in self.closed:  # Don't reopen closed states
            return

        source_cost, source_moves = self.paths[source_search_state]
        new_cost = source_cost + self.cost(source, target, action)

        if target_search_state in self.paths:
            existing_cost, _ = self.paths[target_search_state]
            if new_cost >= existing_cost:
                return

        self.paths[target_search_state] = (new_cost, source_moves + [action])
        h = self.heuristic(target_search_state)
        heapq.heappush(self.search_pq, (new_cost + h, target_search_state))



class SuboptimalCrystalSearchWizard(CrystalSearchWizard):

    def heuristic(self, target: "SearchState") -> float:
        remaining = [loc for loc, bit in self.crystal_index.items() 
                 if not (state.crystals_collected & (1 << bit))]
    
        if not remaining:
            return self.manhattan(state.wizard_loc, self.portal_loc)
        
        to_nearest = min(self.manhattan(state.wizard_loc, c) for c in remaining)
        to_portal = min(self.manhattan(c, self.portal_loc) for c in remaining)
        
        return 2.5 * (to_nearest + to_portal)  # multiplier makes it inadmissible
