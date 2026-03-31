from algos.Players import JMan,JMCTS
from Simulateurs.TTTU import TicTacToeUltimate,play, InterfarceTTTU

game = TicTacToeUltimate()
interface = InterfarceTTTU()

joueur_man = JMan()
joueur_man2 = JMan()
joueur_mcts = JMCTS(interface)

play(joueur_man,joueur_man2)