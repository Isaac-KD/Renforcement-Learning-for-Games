import matplotlib.pyplot as plt

def plot_rewards(reward_list, title="Rewards per Episode"):
    """
    Affiche un graphique des récompenses par épisode.
    
    Args:
        reward_list (list or array-like): Liste des récompenses obtenues à chaque épisode.
        title (str): Titre du graphique.
    """
    if not reward_list:
        print("La liste des récompenses est vide.")
        return

    plt.figure(figsize=(10, 5))
    plt.plot(reward_list, label='Reward')
    plt.xlabel("Épisode")
    plt.ylabel("Récompense")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()