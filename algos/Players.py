from Simulateurs.TicTacToe import TicTacToe
from algos.Qlearning import QLearningAgent
from algos.MCTS import MCTS
import random

class JQlearning():
    def __init__(self,fichier=None,agent=False):
        self.env = TicTacToe()
        self.agent = agent if agent else QLearningAgent.load(fichier) 
    
    def joue(self,validAction,oldpos):
        if oldpos != (-1,-1): 
            self.env.take_action(oldpos,2)
            
        action = self.agent.choose_action(self.env.get_state(),validAction)
        self.env.take_action(action,1)
        return action
    
class JMCTS():
    def __init__(self,interface,simulation=100,exploration_weight=2.4):
        self.interface = interface
        self.mcts = MCTS(interface,simulation,exploration_weight)
    
    def joue(self,validAction,oldpos):
        
        if oldpos != (-1,-1): 
            self.interface.game.take_action(oldpos,2)
            
        action = self.mcts.search()
        self.interface.take_action(action)
        return action
            
class JRandom():
    def __init__(self):
        pass
        
    def joue(self,validActionCount=None,oldpos=None):
        return random.choice(validActionCount) 
    
class JMan():
    def __init__(self):
        pass
        
    def joue(self,validActionCount=None,oldpos=None):
        return tuple(map(int, input(">").split()))