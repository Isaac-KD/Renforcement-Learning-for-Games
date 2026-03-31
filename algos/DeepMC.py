# Les imports
from algos.DeepRL import *

import math

class DeepMCAgent(DeepRLAgent) :
    """
    class fille des algorithmes d'apprentissage profond
    """

    def __init__(self, state_features, nb_actions, layer_dims, alpha=0.1, gamma=0.9, epsilon=0.1) :
        """
        state_features : nombre de caractéristiques d'état
        nb_actions : nombre d'actions possibles
        layer_dims : liste des dimensions des couches du réseau de neurones
        alpha : taux d'apprentissage
        gamma : facteur de discount
        epsilon : taux d'exploration
        memory_size : taille de la mémoire d'expérience
        batch_size : taille du batch d'entraînement
        train_frequency : fréquence d'entraînement (nombre de pas)
        """
        super().__init__(state_features, nb_actions, layer_dims, alpha, gamma, epsilon)

    def simule(self, env, nb_iterations = math.inf) :
        """
        Simule une partie de jeu et retourne une liste de triplets (state, action, reward).
        env : environnement de simulation.
        nb_iterations (optionnel) : si spécifié, limite le nombre d'itérations dans l'environnement à cette valeur.
        """
        X : list[tuple] = []
        Y : list[int] = []
        rewards = 0
        state = env.reset()
        i = 0
        done = False

        while(not done and i < nb_iterations) :
            i += 1
            # On récupère les actions légales
            possible_actions = env.get_legal_actions(state)

            # On choisit une action avec une politique epsilon-greedy 
            _, action, _ = self.choose_action(state, possible_actions)
            # Récupérer l'index de l'action
            action_index = torch.argmax(action).item()
            # Utiliser l'index pour récupérer le tuple correspondant dans le dictionnaire
            action_tuple = self.one_hot_actions[action_index]
                
            next_state, reward, done = env.step(action_tuple)
            if not done and i == nb_iterations :
                # Le nombre maximum d'itérations est atteint et le bot n'a pas finit sa partie.
                reward = env.MIN_REWARD
            
            # Transforamtion en tenseur
            input_tensor = torch.cat( (torch.tensor(state), action) )
            X.append(input_tensor)
            Y.append(reward)
            rewards += reward
            state = next_state
        
        return torch.vstack(X), Y, rewards
    
    def calculQ(self, Y) :
        """
        Calcule les valeurs Q associées à l'historique de la simulation X
        """
        q_values = torch.zeros(len(Y))
        q_values[len(Y) - 1] = Y[-1]

        for i in range(len(Y) - 2, -1, -1) :
            q_values[i] = Y[i] + self.gamma * q_values[i + 1]

        return q_values

    def train(self, env, num_episodes) :

        rewards_list = []

        # Définition de la loss
        criterion = nn.MSELoss()
        
        for _ in tqdm ( range(num_episodes) ) :
            X_train, Y, rewards = self.simule(env, 250)
            Y_train = self.calculQ(Y).unsqueeze(1)

            rewards_list.append(rewards)

            # Enrtrainement du réseau
            self.network_optimizer.zero_grad()  # Réinitialise les gradients
            Y_pred = self.network.forward(X_train)  # Prédiction
            loss = criterion(Y_pred, Y_train)   # Calcul de la perte
            loss.backward() # Rétropropagation
            self.network_optimizer.step()   # Mise à jour des poids
        
        return rewards_list
    

 