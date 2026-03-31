from algos.Qlearning import *
from Simulateurs.MPR import *
from algos.DeepQL import *
from Simulateurs.AbstractSimulator import *
import numpy as np
import copy

def vitese_mean(agent,nb_episode=100):
    l=[]
    pod = PodSim(0, 0, 0, 0, 0, loop=3, boost=0)
    game = PodSimulator(pod)
    for _ in range(nb_episode):
        game.reset()  
        l.append(plays(game,agent,display=False)[0])
    return np.mean(l),l

def accuracy(agent,bot,nb_episode=500):
    l=0
    pod = PodSim(0, 0, 0, 0, 0, loop=3, boost=0)
    game = PodSimulator(pod)
    game2 = copy.deepcopy(game)
    for _ in range(nb_episode):
        game = PodSimulator(pod)
        game2 = copy.deepcopy(game)
        if plays(game,agent,display=False)[1] < plays(game2,bot,display=False)[1]:
            l+=1
    return l/nb_episode

def plot_apprentisage(env,agent,nb_episode):
    l=[]
    bot = SimpleBot(100)
    for _ in range((nb_episode//100)+1):
         train(env, agent, 100)
         l.append(accuracy(agent,bot,50))
    plot_reward(l)
    
    


def set_env(env, checkpoints):
    env.checkpoints = checkpoints
    env.N_checkpoints = len(checkpoints)
    env.current_checkpoint = 1
    env.pod.x = env.checkpoints[0][0]
    env.pod.y = env.checkpoints[0][1]
    env.pod.loop=0
    env.tour=0
    
    
def train_with_evolution(env, agent, num_episodes, eps, save=False, namefile="new_Qagent.pkl"):

    # checkpoints fixes
    checkpoints = np.column_stack((
        np.random.randint(0, 16000, size=5),
        np.random.randint(0, 9000, size=5)
    ))
    agent.set_epsilon(eps)
    
    reward_list    = []
    reward_mean    = []
    numbers_steps  = []
    game           = PodSimulator(PodSim(0, 0, 0, 0, 0, loop=1, boost=0))
    
    total_steps = 0
    for episode in range(num_episodes):
        set_env(game, checkpoints)
        state = env.reset()
        done = False
        cum_reward = 0
        steps = 0
        
        # un épisode complet
        while not done:
            possible_actions = env.get_legal_actions(state)
            random.shuffle(possible_actions)
            action = agent.choose_action(state, possible_actions)
            next_state, reward, done = env.step(action)
            
            cum_reward += reward
            steps += 1
            total_steps += 1
            
            # mise à jour Q
            next_acts = env.get_legal_actions(next_state)
            agent.update_q_value(state, action, reward, next_state, next_acts, done)
            state = next_state
        
 
        reward_list.append(cum_reward)
        
 
        reward_mean.append(cum_reward / max(1, steps))
        
        # mesure du nombre de pas tous les 50 épisodes
        if episode % 50 == 0:
            agent.set_epsilon(0)
            _, step_count, _ = plays(game, agent, display=False, delay=0.05, max_steps=3000)
            numbers_steps.append(step_count)
            agent.set_epsilon(eps)
        
        if episode % 100 == 0:
            print(f"Episode {episode}/{num_episodes} – Reward={cum_reward:.2f} – Steps={steps}")
    
    if save:
        agent.save(namefile)
    return reward_list, reward_mean, numbers_steps

def test_epsilon_variations(env, num_episodes):
    """
    Teste plusieurs ε, trace pour chacun :
     - la courbe des rewards cumulés par épisode
     - la courbe du nombre de pas (tous les 50 épisodes)
    """
    epsilons = [0.2, 0.8]
    eval_points = list(range(0, num_episodes, 50))
    
    all_rewards      = {}
    all_steps        = {}
    
    for eps in epsilons:
        agent = QLearningAgent(epsilon=eps)
        print(f"\n Entraînement avec ε = {eps}")
        
        rewards, _, steps = train_with_evolution(
            env, agent,
            num_episodes=num_episodes,
            eps=eps,
            save=False
        )
        all_rewards[eps] = rewards
        all_steps[eps]   = steps
    
    # -- Tracé des rewards cumulés --
    plt.figure(figsize=(10,4))
    for eps, rewards in all_rewards.items():
        plt.plot(range(num_episodes), rewards, label=f"ε = {eps}")
    plt.xlabel("Épisode")
    plt.ylabel("Reward cumulé")
    plt.title("Reward cumulé par épisode pour différents ε")
    plt.legend()
    plt.grid(True)
    
    # -- Tracé du nombre de pas --
    plt.figure(figsize=(10,4))
    for eps, steps in all_steps.items():
        plt.plot(eval_points[:len(steps)], steps, label=f"ε = {eps}")
    plt.xlabel("Épisode")
    plt.ylabel("Nombre de pas (mesuré tous les 50 épisodes)")
    plt.title("Performance (steps) selon ε")
    plt.legend()
    plt.grid(True)
    
    plt.show()
    
    return all_rewards, all_steps
    
    
def average_distance():
    #fonction qui permet de voir les distances entre un pod et un checkpoint
    # pour bien discrétiser
    agent = SimpleBot()
    pod = PodSim(0, 0, 0, 0, 0, boost=True)
    env = PodSimulator(pod)
    
    distances = []
    for _ in range(100):
        checkpoints = np.column_stack(( np.random.randint(0, 16000, size=3), 
                                        np.random.randint(0, 9000, size=3)))
        set_env(env, checkpoints)
        _, _, distance = plays(env, agent, display=False)
        distances.extend(distance)
        
    max_distance = max(distances)

    # Définir les bords des intervalles (bins) de 500 à 500 unités
    bins = np.arange(600, 1500, 50)

    # Création de l'histogramme
    plt.hist(distances, bins=bins, edgecolor='black')
    plt.xlabel('Distance')
    plt.ylabel("Effectif")
    plt.title("Histogramme des distances 600 à 1500 pas de 50")
    plt.xticks(bins)  # Afficher les bornes sur l'axe des x
    plt.show()
             
             
             
             
             
             
             
agent = QLearningAgent()
pod = PodSim(0, 0, 0, 0, 0, boost=True)
env = PodSimulator(pod)


test_epsilon_variations(env, 101)
exit(0)




test=1

if test : 
    train(env,agent,1000)
    agent.save("QAgent.pkl")
      
   
else:
    agent =  QLearningAgent.load("Qagent_mpr_1k.pkl")
    agent.q_table = { key:round(val,5) for key,val in agent.q_table.items()}     
    agent.epsilon=0
    
 

    while True:
        checkpoints = np.column_stack(( np.random.randint(0, 16000, size=5), 
                                        np.random.randint(0, 9000, size=5)))
        set_env(env, checkpoints)
        plays(env, agent)
    
    
    """
    simpleAgent = SimpleBot()
    qAgent_vs_simple(agent, simpleAgent, env, 1000)"""