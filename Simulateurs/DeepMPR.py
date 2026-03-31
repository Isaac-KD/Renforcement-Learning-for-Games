from Simulateurs.AbstractSimulator import AbstractSimulator
from typing import List, Any, Tuple
import math
import random
import torch
import numpy as np
import copy
from math import sqrt, atan2
import matplotlib.pyplot as plt


# ---------------------------
# Global Constants and Utility Functions
# ---------------------------
FRICTION = 0.85
BOOST_SPEED = 650   # Boost thrust value
MAX_THRUST = 100
MAX_ANGLE_CHANGE = 18  # Maximum rotation per turn (in degrees)
CHECKPOINT_RADIUS = 600
laps = 1  # Number of laps (example value)
map_center = [8000, 4500]   # Center of the map

def map_value(v, frommin, frommax, tomin, tomax):
    return tomin + (tomax - tomin) * (v - frommin) / (frommax - frommin)

def calc_absolute_angle(x1, y1, x2, y2):
    vector_1 = np.array([x1, y1])
    vector_2 = np.array([x2, y2])
    norm1 = np.clip(np.linalg.norm(vector_1), 0.00001, 1e8)
    norm2 = np.clip(np.linalg.norm(vector_2), 0.00001, 1e8)
    unit_vector_1 = vector_1 / norm1
    unit_vector_2 = vector_2 / norm2
    dot_product = np.dot(unit_vector_1, unit_vector_2)
    dot_product = np.clip(dot_product, -1, 1)
    return np.degrees(np.arccos(dot_product))

def calc_angle(x1, y1, x2, y2):
    return np.degrees(np.arctan2(y2 - y1, x2 - x1))

# ---------------------------
# Pod Simulation Class (with Physics Update)
# ---------------------------
class PodSim:
    def __init__(self, x, y, vx, vy, angle, loop=0, boost=True):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.angle = angle  # in degrees
        self.loop = loop    # number of laps completed
        self.boost = boost  # boost availability

    def rotate_towards(self, target_x, target_y):
        # Rotate current angle toward the target point, limited by MAX_ANGLE_CHANGE.
        desired_angle = math.degrees(math.atan2(target_y - self.y, target_x - self.x)) % 360
        current_angle = self.angle % 360
        diff = (desired_angle - current_angle + 180) % 360 - 180
        if diff > MAX_ANGLE_CHANGE:
            diff = MAX_ANGLE_CHANGE
        elif diff < -MAX_ANGLE_CHANGE:
            diff = -MAX_ANGLE_CHANGE
        self.angle = (current_angle + diff) % 360

    def update_physics(self, thrust_value):
        # Apply thrust in the direction of the current angle.
        if thrust_value == "BOOST":
            thrust = BOOST_SPEED
        else:
            thrust = float(thrust_value)
        rad = math.radians(self.angle)
        ax = math.cos(rad) * thrust
        ay = math.sin(rad) * thrust
        self.vx = (self.vx + ax) * FRICTION
        self.vy = (self.vy + ay) * FRICTION
        self.x += self.vx
        self.y += self.vy

    def reaches_checkpoint(self, checkpoint):
        dx = checkpoint[0] - self.x
        dy = checkpoint[1] - self.y
        d = math.sqrt(dx * dx + dy * dy)
        return d <= CHECKPOINT_RADIUS

    def __repr__(self):
        return (f"PodSim(x={self.x:.2f}, y={self.y:.2f}, vx={self.vx:.2f}, vy={self.vy:.2f}, "
                f"angle={self.angle:.2f}°, loop={self.loop}, boost={self.boost})")
    
# ---------------------------
# Simulator Class Implementation
# ---------------------------

class PodSimulator(AbstractSimulator):
    def __init__(self, pod: PodSim):
        self.pod = pod
        self.reset()
        self.dist_total = 0
        self.tour=0

        self.MIN_REWARD = -50

    #@staticmethod
    def init_map(self):
        """
        Creates a list of checkpoints with a variable length between 3 and 5.
        Each checkpoint is represented by a pair of random coordinates (x, y).
        """
        N: int = random.randint(3, 5)   # Number of checkpoints
        l = [(random.randint(0, 16000), random.randint(0, 9000)) for _ in range(N)]
        self.dist_total = 0
        for i in range(len(l)):
            self.dist_total += np.sqrt((l[i][0]-l[(i+1)%N][0])**2+(l[i][1]-l[(i+1)%N][1])**2)*laps  # modulo N car il doit retroun a poitn de depart a la fin du circuit
        return l

    def set_checkpoint(self, checkpoint: int) -> None:
        """
        Set the current checkpoint coordinate.
        """
        self.current_checkpoint = checkpoint

    def get_legal_actions(self, state: Any) -> List[Any]:
        """
        Retourne la liste des actions légales possibles.
        Chaque action est un tuple (rotation_command, thrust, boost_flag)
        """
        actions = []
        possible_rotations = [-18, -5, 0, 5, 18]
        possible_boost = [True, False] if self.pod.boost else [False]
        
        for rotation in possible_rotations:
            for thrust in [1, 25, 50, 75, 100]:
                for boost in possible_boost:
                    actions.append((rotation, thrust, boost))
        return actions


    def take_action(self, action: Any, player: Any = None) -> Any:
        """
        Exécute l'action de l'agent.
        L'action est un tuple (rotation_command, thrust, boost_flag).
        - On applique d'abord la rotation commandée (en s'assurant de ne pas dépasser MAX_ANGLE_CHANGE).
        - Ensuite, on applique la poussée (ou le boost) pour mettre à jour la physique du pod.
        """

        rotation_command, thrust, boost_flag = action

        # Appliquer la rotation commandée en s'assurant de respecter la limite de rotation
        rotation = np.clip(rotation_command, -MAX_ANGLE_CHANGE, MAX_ANGLE_CHANGE)
        self.pod.angle = (self.pod.angle + rotation) % 360

        # Mettre à jour la physique avec la poussée ou le boost
        if boost_flag and self.pod.boost:
            thrust_value = "BOOST"
            self.pod.boost = False
        else:
            thrust_value = str(thrust)
        self.pod.update_physics(thrust_value)

        return self.get_discreet_state()


    def get_state(self) -> Any:
        """
        Returns the current state of the simulator as a dictionary.
        """
        
        distance_to_checkpoint = math.sqrt((self.checkpoints[self.current_checkpoint][0] - self.pod.x) ** 2 +
                                           (self.checkpoints[self.current_checkpoint][1] - self.pod.y) ** 2)
        
        velocity = math.sqrt(self.pod.vx ** 2 + self.pod.vy ** 2)

        angle_to_checkpoint = calc_angle(self.pod.x, self.pod.y, self.checkpoints[self.current_checkpoint][0], self.checkpoints[self.current_checkpoint][1])

        angle_error = (angle_to_checkpoint - self.pod.angle + 180) % 360 - 180

        return (distance_to_checkpoint, velocity, angle_error)
        
    def victory(self, player: Any) -> bool:
        """
        Returns True if the pod has completed the required number of laps.
        """
        #print(" victory",self.pod.loop, "laps", laps*self.N_checkpoints)
        return self.pod.loop >= laps*self.N_checkpoints
    
    def get_discreet_state(self) -> Tuple[int, int, int]:
        """
        Retourne l'état discret sous la forme d'un tuple (distance_state, speed_state, angle_state) :

        - distance_state : discrétisation de la distance entre le pod et le checkpoint courant.
            0 : distance ≤ 700
            1 : 700 < distance ≤ 900
            2 : 900 < distance ≤ 1000
            3 : 1000 < distance ≤ 1500
            4 : distance > 1500

        - speed_state : discrétisation de la vitesse (norme du vecteur vitesse) :
            0 : vitesse < 300
            1 : 300 ≤ vitesse ≤ 400
            2 : vitesse > 400

        - angle_state : discrétisation de l'erreur d'angle entre la direction vers le checkpoint et l'angle du pod.
            On définit 7 catégories :
            * angle_error < -18°         → angle_state = -3
            * -18° ≤ angle_error < -10°    → angle_state = -2
            * -10° ≤ angle_error < -2°     → angle_state = -1
            * -2° ≤ angle_error ≤ 2°       → angle_state = 0
            * 2° < angle_error ≤ 10°       → angle_state = 1
            * 10° < angle_error ≤ 18°      → angle_state = 2
            * angle_error > 18°            → angle_state = 3
        """
        # Discrétisation de la distance
        cp_x, cp_y = self.checkpoints[self.current_checkpoint]
        dx = cp_x - self.pod.x
        dy = cp_y - self.pod.y
        distance = math.sqrt(dx ** 2 + dy ** 2)
        if distance <= 900:
            distance_state = 0
        elif distance <= 1500:
            distance_state = 1
        elif distance <= 2500:
            distance_state = 2
        elif distance <= 3000:
            distance_state = 3
        else:
            distance_state = 4

        # Discrétisation de la vitesse
        speed = math.sqrt(self.pod.vx ** 2 + self.pod.vy ** 2)
        if speed < 300:
            speed_state = 0
        elif speed <= 400:
            speed_state = 1
        else:
            speed_state = 2

        # Calcul de l'erreur d'angle
        angle_to_cp = calc_angle(self.pod.x, self.pod.y, cp_x, cp_y)
        angle_error = (angle_to_cp - self.pod.angle + 180) % 360 - 180
        # Discrétisation selon les seuils demandés
        if angle_error < -18:
            angle_state = -3
        elif angle_error < -10:
            angle_state = -2
        elif angle_error < -2:
            angle_state = -1
        elif angle_error <= 2:
            angle_state = 0
        elif angle_error <= 10:
            angle_state = 1
        elif angle_error <= 18:
            angle_state = 2
        else:
            angle_state = 3

        return (distance_state, speed_state, angle_state)

    def get_reward(self, state: Tuple[int, int, int], rotation_command: float, checkpoint_reached: bool) -> float:
        distance_state, speed_state, angle_state = state
        reward = 0.0
        
        # Récompense en fonction de la distance :
        if distance_state == 4:
            reward -= 10
        elif distance_state == 3:
            reward -= 5
        elif distance_state == 2:
            reward += 1
        elif distance_state == 1:
            reward += 5
        else:  # distance_state == 0 (très proche)
            reward += 10
        
        # Récompense en fonction de l'alignement (en se basant sur l'erreur discrétisée de l'angle) :
        # Vous pouvez ajuster ces valeurs selon le comportement désiré.
        if abs(angle_state) == 3:
            reward -= 10
        elif abs(angle_state) == 2:
            reward -= 5
        elif abs(angle_state) == 1:
            reward += 1
        else:  # angle_state == 0 (parfaitement aligné)
            reward += 5
            
        # Récompense en fonction de la vitesse :
        # Par exemple, en supposant que l'état '0' (faible vitesse) soit préférable lorsque le pod est proche
        if speed_state == 2:
            reward -= 5
        elif speed_state == 1:
            reward += 1
        else:  # speed_state == 0 (faible vitesse)
            reward += 3
        
        # Bonus pour le boost en cas de conditions optimales (par exemple, si le pod est très éloigné et bien aligné)
        if self.pod.boost and distance_state == 4 and abs(angle_state) == 0:
            reward += 5

        # Récompense forte en cas d'atteinte du checkpoint
        if checkpoint_reached:
            reward += 50

        return reward

    def step(self, action: Any, player: Any = None) -> Tuple[Any, float, bool]:
        """
        Exécute une étape de simulation en appliquant l'action donnée, met à jour l'état du pod
        et renvoie :
        - l'état discret (distance, vitesse, angle_error),
        - la récompense calculée,
        - un booléen indiquant si la condition de victoire est atteinte.
        
        L'action est désormais un tuple (rotation_command, thrust, boost_flag).
        """
        self.tour += 1

        # Appliquer l'action qui inclut la rotation
        state = self.take_action(action, player)

        # Extraction de la commande de rotation depuis l'action
        rotation_command = action[0]

        # Vérifier si le pod a atteint le checkpoint courant
        checkpoint_hit = self.pod.reaches_checkpoint(self.checkpoints[self.current_checkpoint])
        
        # Calculer la récompense en passant l'état discret, la commande de rotation et l'information sur le checkpoint
        reward = self.get_reward(self.get_discreet_state(), rotation_command, checkpoint_hit)

        # Si le checkpoint est atteint, passer au suivant et mettre à jour le nombre de tours
        if checkpoint_hit:
            self.current_checkpoint = (self.current_checkpoint + 1) % self.N_checkpoints
            self.pod.loop += 1

        # Vérifier la condition de victoire
        done = self.victory(None)

        return state, reward, done
    
    def play(self, agent: any):
        """
        Joue un épisode avec la politique apprise par l'agent pris en argument
        et affiche en direct la position du pod et des checkpoints.
        """
        self.reset()
        state = self.get_state()
        done = False

        # Initialiser les positions des checkpoints
        checkpoints_x = [checkpoint[0] for checkpoint in self.checkpoints]
        checkpoints_y = [checkpoint[1] for checkpoint in self.checkpoints]

        # Configurer le graphique
        plt.ion()  # Activer le mode interactif
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(checkpoints_x, checkpoints_y, color='red', label="Checkpoints", zorder=5)
        pod_point, = ax.plot([], [], 'bo', label="Pod Position")  # Point unique pour le pod

        # Fixer les limites des axes pour inclure tous les checkpoints
        margin = 10  # Marge autour des checkpoints pour une meilleure visibilité
        ax.set_xlim(min(checkpoints_x) - margin, max(checkpoints_x) + margin)
        ax.set_ylim(min(checkpoints_y) - margin, max(checkpoints_y) + margin)

        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        ax.set_title('Pod Position and Checkpoints')
        ax.legend()
        ax.grid()

        while not done:
            # Obtenir les actions possibles et choisir une action
            possible_actions = self.get_legal_actions(state)
            action, _, _ = agent.choose_action(state, possible_actions, epsilon=0)

            # Effectuer une étape de simulation
            next_state, _, done = self.step(action)

            # Mettre à jour la position actuelle du pod sur le graphique
            pod_point.set_data([self.pod.x], [self.pod.y])

            # Redessiner le graphique
            fig.canvas.draw()
            fig.canvas.flush_events()

            state = next_state

        plt.ioff()  # Désactiver le mode interactif
        plt.show()
    
    def reset(self):
        self.checkpoints = self.init_map()
        self.N_checkpoints = len(self.checkpoints)
        self.current_checkpoint = 1
        self.pod.x = self.checkpoints[0][0]
        self.pod.y = self.checkpoints[0][1]
        self.pod.angle = 0
        self.pod.vx = 0
        self.pod.vy = 0
        self.pod.loop=0
        self.pod.boost = True
        self.tour=0
        return self.get_discreet_state()
    
    
    


def plays_deep(simulator, agent, max_steps=3000, delay=0.005, display=True, data=False):
    """
    Joue une trajectoire avec un DeepQLAgent, en traçant la « trainée » colorée selon l'accélération.
    """
    nb_tour = 0
    state = simulator.get_discreet_state()
    step_count = 0
    distances = []

    # distance initiale
    cp_x, cp_y = simulator.checkpoints[simulator.current_checkpoint]
    initial_distance = math.hypot(cp_x - simulator.pod.x, cp_y - simulator.pod.y)
    distances.append(initial_distance)

    # positions/vitesse précédentes
    prev_x, prev_y = simulator.pod.x, simulator.pod.y
    prev_speed = math.hypot(simulator.pod.vx, simulator.pod.vy)

    if display:
        fig, ax = plt.subplots()
        ax.set_xlim(-16000 * 0.3, 16000 * 1.3)
        ax.set_ylim(-9000 * 0.3, 9000 * 1.3)
        # checkpoints
        xs, ys = zip(*simulator.checkpoints)
        ax.scatter(xs, ys, c='red', s=200, label='Checkpoints')
        pod_marker, = ax.plot([], [], 'bo', markersize=10, label='Pod')
        action_text = ax.text(0, 0, "", fontsize=12, color="blue",
                              bbox=dict(facecolor='white', alpha=0.6))
        angle_text = ax.text(0, 0, "", fontsize=12, color="green",
                             bbox=dict(facecolor='white', alpha=0.6))
        ax.legend()

    while step_count < max_steps:
        # 1) récupérer les actions légales (raw)
        raw_actions = simulator.get_legal_actions(state)
        # 2) convertir en one-hot :
        onehot_actions = agent.actions_to_one_hot(raw_actions)
        # 3) choisir action via DeepQLAgent → (onehot_vector, q_value)
        action_oh, q_val = agent.choose_action(state, onehot_actions, network="Actor")
        # 4) retrouver l’action réelle
        idx = torch.argmax(action_oh).item()
        action = agent.one_hot_actions[idx]

        # 5) faire un pas de simu
        next_state, reward, done = simulator.step(action, agent)

        # distance au checkpoint
        cp_x, cp_y = simulator.checkpoints[simulator.current_checkpoint]
        dist = math.hypot(cp_x - simulator.pod.x, cp_y - simulator.pod.y)
        distances.append(dist)

        if display:
            curr_x, curr_y = simulator.pod.x, simulator.pod.y
            curr_speed = math.hypot(simulator.pod.vx, simulator.pod.vy)
            accel = curr_speed - prev_speed
            color = 'green' if accel > 0 else 'red'
            ax.plot([prev_x, curr_x], [prev_y, curr_y], color=color, linewidth=2)

            pod_marker.set_data([curr_x], [curr_y])
            action_text.set_position((curr_x + 500, curr_y + 500))
            action_text.set_text(f"Action: {action}")
            # angle
            angle_to_cp = calc_angle(curr_x, curr_y, cp_x, cp_y)
            angle_diff = (angle_to_cp - simulator.pod.angle + 180) % 360 - 180
            angle_text.set_position((curr_x + 500, curr_y - 500))
            angle_text.set_text(f"Angle: {angle_diff:.1f}°")

            plt.draw()
            plt.pause(delay)
            prev_x, prev_y, prev_speed = curr_x, curr_y, curr_speed

        if data:
            print(f"Step {step_count:4d} | Action={action} | Q={q_val:.2f} | Reward={reward:.2f} | Dist={dist:.2f}")

        if done:
            if data:
                print("Victoire !")
            break

        state = next_state
        step_count += 1
        if simulator.pod.loop % simulator.N_checkpoints == 0:
            nb_tour += 1
        if data:
            print("Nb tour :", nb_tour)

    if display:
        plt.show()

    return simulator.dist_total / max(1, step_count), step_count, distances

