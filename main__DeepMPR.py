from algos.DeepQL import *
from Simulateurs.DeepMPR import *

from Tools.plot_tools import plot_rewards
env = PodSimulator(PodSim(0, 0, 0, 0, 0, loop=3, boost=0))
agent = DeepQLAgent(3, 50,[53, 128, 64, 1])

test = 0

if test == 0:
    reward = agent.train(env, 200)
    agent.save()
    
else:
    agent = agent.load()
    plays_deep(env, agent)























