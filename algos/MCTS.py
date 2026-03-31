import random
import math
import copy
from typing import List, Optional, Generic
from Simulateurs.AbstractSimulator import GameInterface,StateType,MoveType

class Node(Generic[StateType, MoveType]):
    """Représente un nœud dans l'arbre MCTS."""
    def __init__(self, state: GameInterface[StateType, MoveType], parent: Optional['Node'] = None, move: Optional[MoveType] = None, exploration_weight: float = 2.0):
        self.state: GameInterface[StateType, MoveType] = state
        self.parent: Optional['Node'] = parent
        self.move: Optional[MoveType] = move # Le coup qui a mené à cet état
        self.children: List['Node'] = []
        self.visits: int = 0
        self.wins: float = 0.0 
        self.exploration_weight: float = exploration_weight
        self._untried_actions: Optional[List[MoveType]] = None 

    def _get_untried_actions(self) -> List[MoveType]:
        """Récupère les actions non encore explorées depuis ce nœud."""
        if self._untried_actions is None:
            self._untried_actions = self.state.get_legal_actions()
        return self._untried_actions

    def is_fully_expanded(self) -> bool:
        """Vérifie si toutes les actions possibles depuis ce nœud ont été explorées."""
        return not self._get_untried_actions()

    def is_terminal(self) -> bool:
        """Vérifie si ce nœud représente un état terminal du jeu."""
        return self.state.is_terminal()

    def expand(self) -> 'Node':
        """
        Étend le nœud en ajoutant un nouvel enfant correspondant à une action non essayée.
        Retourne le nouveau nœud enfant.
        """
        if self.is_terminal():
             raise Exception("Impossible d'étendre un nœud terminal.")
        if not self._get_untried_actions():
             raise Exception("Impossible d'étendre un nœud déjà complètement étendu.")

        action = self._get_untried_actions().pop(random.randrange(len(self._get_untried_actions())))
        next_state = self.state.take_action(action)
        child_node = Node(
            state=next_state,
            parent=self,
            move=action,
            exploration_weight=self.exploration_weight
        )
        self.children.append(child_node)
        return child_node

    def select_best_child(self) -> 'Node':
        """
        Sélectionne le meilleur enfant en utilisant la formule UCB1.
        Ajoute un petit epsilon pour éviter la division par zéro pour les enfants non visités.
        """
        if not self.children:
            raise ValueError("Aucun enfant à sélectionner.")

        log_parent_visits = math.log(self.visits + 1e-6) # Ajout d'epsilon pour la stabilité

        def ucb1(child: Node) -> float:
            # Ajout d'epsilon pour éviter la division par zéro si visits == 0
            exploitation_term = child.wins / (child.visits + 1e-6)
            exploration_term = self.exploration_weight * math.sqrt(log_parent_visits / (child.visits + 1e-6))
            return exploitation_term + exploration_term

        return max(self.children, key=ucb1)

    def find_most_visited_child(self) -> 'Node':
        """Retourne l'enfant le plus visité (utilisé pour choisir le coup final)."""
        if not self.children:
            raise ValueError("Aucun enfant à sélectionner.")
        return max(self.children, key=lambda child: child.visits)


class MCTS(Generic[StateType, MoveType]):
    """Implémente l'algorithme Monte Carlo Tree Search."""
    # Assume que l'IA joue toujours en tant que 'x'.
    # Le résultat +1 signifie une victoire pour 'x', -1 pour 'o', 0 pour une égalité.
    AI_PLAYER_SYMBOL = 1 #'x'
    OPPONENT_PLAYER_SYMBOL = 2 #'o'

    def __init__(self, initial_state: GameInterface[StateType, MoveType], simulations: int = 1000, exploration_weight: float = 2.0):
        if not isinstance(initial_state, GameInterface):
             raise TypeError("initial_state doit implémenter GameInterface.")
        self.root_state: GameInterface[StateType, MoveType] = initial_state
        self.simulations: int = simulations
        self.exploration_weight: float = exploration_weight

    def search(self) -> Optional[MoveType]:
        """
        Exécute l'algorithme MCTS pour trouver le meilleur coup depuis l'état racine.
        Retourne le meilleur coup trouvé ou None si aucun coup n'est possible.
        """
        root = Node[StateType, MoveType](
            state=copy.deepcopy(self.root_state), # Utiliser une copie pour ne pas modifier l'état original
            exploration_weight=self.exploration_weight
        )

        if root.is_terminal():
            print("Warning: MCTS search started from a terminal node.")
            raise ValueError
        
        for _ in range(self.simulations):
            node = self._select_node(root)
            simulation_result = self._simulate_random_playout(node.state)
            self._backpropagate(node, simulation_result)

        if not root.children:
             print("Warning: MCTS root node has no children after simulations.")
             legal_actions = root.state.get_legal_actions()
             return random.choice(legal_actions) if legal_actions else None


        # Choisir le coup basé sur le plus grand nombre de visites (plus robuste que UCB sans exploration)
        best_move_node = root.find_most_visited_child()
        return best_move_node.move

    def _select_node(self, node: Node) -> Node:
        """Phase de Sélection et Expansion."""
        while not node.is_terminal():
            if not node.is_fully_expanded():
                # Si le nœud n'est pas complètement étendu, on l'étend...
                return node.expand()
            else:
                # ...sinon, on sélectionne le meilleur enfant et on continue la descente.
                if not node.children: # Sécurité : ne devrait pas arriver si non terminal et full expand
                     break
                node = node.select_best_child()
        # Si on atteint un nœud terminal pendant la sélection, on le retourne pour la simulation.
        return node

    def _simulate_random_playout(self, state: GameInterface[StateType, MoveType]) -> Optional[str]:
        """Phase de Simulation : joue aléatoirement jusqu'à la fin."""
        current_state = copy.deepcopy(state) # Simuler sur une copie

        while not current_state.is_terminal():
            legal_actions = current_state.get_legal_actions()
            if not legal_actions:
                # Devrait être couvert par is_terminal, mais sécurité
                return None # Considéré comme une égalité ou une situation imprévue
            action = random.choice(legal_actions)
            current_state = current_state.take_action(action)

        return current_state.get_winner() # Retourne 'x', 'o', ou None (égalité)

    def _backpropagate(self, node: Node, result: Optional[str]) -> None:
        """Phase de Rétropropagation : met à jour les statistiques des nœuds."""
        current_node: Optional[Node] = node
        while current_node is not None:
            current_node.visits += 1
            # Mise à jour des victoires du point de vue du joueur AI ('x')
            if result == self.AI_PLAYER_SYMBOL:
                current_node.wins += 1.0
            elif result == self.OPPONENT_PLAYER_SYMBOL:
                # Pas d'incrément si l'adversaire gagne (ou on pourrait faire -1 si on veut)
                 pass # Ou current_node.wins -= 1.0 si strictement zero-sum
            elif result is None: # Égalité
                current_node.wins += 0.5 # Score neutre pour une égalité

            current_node = current_node.parent