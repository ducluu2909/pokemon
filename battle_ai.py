import random
from Pokemon import Pokemon_Types

class BattleAI:
    def __init__(self):
        self.q_table = {}
        self.learning_rate = 0.1
        self.exploration_rate = 0.1
        self.opponent_type = None

    def get_decision(self, battle_state):
        """Parses dialogue, then decides on an action."""
        # --- Perception ---
        dialogue = " ".join(battle_state['dialogue'])
        opponent_name = None

        if "wild" in dialogue and "appeared!" in dialogue:
            opponent_name = dialogue.split()[dialogue.split().index("wild") + 1].replace('!', '')
        elif "sent out" in dialogue:
            opponent_name = dialogue.split()[dialogue.split().index("out") + 1].replace('!', '')

        if opponent_name:
            self.opponent_type = Pokemon_Types.get(opponent_name)
            print(f"AI PERCEPTION: Opponent is {opponent_name} (Type: {self.opponent_type})")

        # --- Decision ---
        # Exploration: try a random move
        if random.random() < self.exploration_rate:
            print("AI ACTION: Exploring with a random move.")
            return {'action': 'attack', 'move': random.choice(battle_state['player_pokemon_moves'])}
        
        # Exploitation: use knowledge to pick the best move
        else:
            best_move = None
            best_score = -float('inf')

            for move in battle_state['player_pokemon_moves']:
                # Get the score from the Q-table, default to 0 if unknown
                score = self.q_table.get((str(self.opponent_type), move['type']), 0)
                if score > best_score:
                    best_score = score
                    best_move = move
            
            print(f"AI ACTION: Exploiting knowledge. Best move is {best_move['name'] if best_move else 'undecided'}.")
            return {'action': 'attack', 'move': best_move}

    def learn_from_feedback(self, last_state, last_action, feedback_dialogue):
        """Updates the Q-table based on battle text feedback."""
        reward = 0
        if "super effective" in feedback_dialogue: reward = 1
        elif "not very effective" in feedback_dialogue: reward = -1

        if reward != 0 and last_state and last_action:
            state_key = (str(last_state['opponent_type']), last_action['move']['type'])
            old_score = self.q_table.get(state_key, 0)
            new_score = old_score + self.learning_rate * (reward - old_score)
            self.q_table[state_key] = new_score
            print(f"AI LEARNING: Score for {state_key[1]} vs {state_key[0]} updated to {new_score:.2f}")