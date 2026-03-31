from algos.Players import JQlearning,JMan,JRandom
from algos.Qlearning import QLearningAgent,train
from Simulateurs.TTTU import TicTacToeUltimate,play
import matplotlib.pyplot as plt
import copy
        
def accuracy(play_fonction,agent,witness,nb_iteration=100):
    l=[0,0,0]
    affiche=False
    for _ in range(nb_iteration):
        i = play_fonction(agent,witness,affiche)%3
        agent.env.reset()
        try:
            witness.env.reset()
        except: pass
        l[i]+=1
        
    return 1-l[2]/nb_iteration,l[1]/nb_iteration,l

def graphique_training_simple():
    agent = QLearningAgent()
    env = TicTacToeUltimate()
    random_agent = JRandom()

    nb_train = []
    accuracy_progression = []
    accuracy_not_fail_progression = []

    for episodes in range(30):
        train(env, agent, 500, save=False)
        trained_agent = JQlearning(agent=agent)

        acc_fail, acc_win, _ = accuracy(play, trained_agent, random_agent)
        nb_train.append(episodes*500)
        accuracy_progression.append(acc_win)
        accuracy_not_fail_progression.append(acc_fail)

    plt.figure(figsize=(10, 5))
    plt.plot(nb_train, accuracy_progression, label="Taux de victoire contre Random", color='blue')
    plt.plot(nb_train, accuracy_not_fail_progression, label="Taux de victoire+Null contre Random", color='red')
    plt.title("Progression de l'agent Q-Learning contre un agent aléatoire")
    plt.xlabel("Nombre d'épisodes d'entraînement")
    plt.ylabel("Taux de victoire")
    plt.legend()
    plt.grid(True)
    plt.show()

graphique_training_simple()

agent = QLearningAgent()
env = TicTacToeUltimate()
reward_list=train(env,agent,1000,save=True)  
agent.epsilon=0

j1 = JQlearning(agent = agent)
j2 = JMan()
j3 = JRandom()
print(accuracy(play,j1,j3)) 
print(accuracy(play,j1,copy.deepcopy(j1))) 
play(j1,j2)
print()
