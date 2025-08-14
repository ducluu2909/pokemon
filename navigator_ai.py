import random
import pygame
import json
import os
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"AI is configured to use device: {device}")

# --- DEFINE THE NETWORK BLUEPRINT FIRST ---
class QNetwork(nn.Module):
    def __init__(self):
        super(QNetwork, self).__init__()
        # This is a simple example architecture
        # 2 inputs (x, y), 2 hidden layers, 4 outputs (scores for up, down, left, right)
        self.fc1 = nn.Linear(2, 128) 
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 4)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class NavigatorAI:
    def __init__(self, walk_speed, player_rect, device):
        self.walk_speed = walk_speed
        self.player_rect = player_rect
        self.q_table = {}
        self.visited_doors = set()
        self.learning_rate = 0.5      # How quickly it learns from new information
        self.learning_rate_decay = 0.9999
        self.min_learning_rate = 0.05        
        self.discount_factor = 0.75  # How much it values future rewards
        self.exploration_rate = 0.1   # How often it tries a random move
        self.decision_cooldown = 10 # Wait 100 frames between decisions
        self.decision_timer = 0  # Timer to manage decision cooldown
        self.main_network = QNetwork().to(device)
        self.target_network = QNetwork().to(device)
        # Add a file path for the log
        self.q_table_file = 'q_table_log.json'  
        self.load_q_table()      
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # --- DEFINE THE DICTIONARY HERE ---
        self.move_to_key = {
            'up': pygame.K_UP,
            'down': pygame.K_DOWN,
            'left': pygame.K_LEFT,
            'right': pygame.K_RIGHT
        }
    def load_q_table(self):
        """Loads the Q-table from a file if it exists."""
        if os.path.exists(self.q_table_file):
            try:
                with open(self.q_table_file, 'r') as f:
                    q_table_str_keys = json.load(f)
                    # Convert the string keys back into tuple keys
                    self.q_table = {eval(k): v for k, v in q_table_str_keys.items()}

                print(f"AI KNOWLEDGE: Q-table loaded successfully from {self.q_table_file}")
            except Exception as e:
                print(f"Error loading Q-table, starting fresh: {e}")
                self.q_table = {}
        else:
            print("AI KNOWLEDGE: No Q-table file found, starting fresh.")
            self.q_table = {}
    def get_decision(self, game_state):
        """
        Decides on an action by checking for dialogue, then using Q-learning
        to either explore the map or exploit its learned knowledge.
        """
        state_tensor = torch.FloatTensor(game_state['player_pos']).unsqueeze(0).to(device)
        # --- 1. Check Cooldown Timer ---
        if self.decision_timer > 0:
            self.decision_timer -= 1
            return None

        # --- 2. Make a Decision ---
        decision = None
        dialogue = game_state.get('dialogue', [])

        # If dialogue is on screen, the only valid action is to interact.
        if dialogue and any(line.strip() for line in dialogue):
            decision = 'action'
        else:
            # If no dialogue, the AI can move. It will learn about walls by bumping into them.
            state_key = (game_state['current_stage'], game_state['player_pos'])
            possible_moves = ['up', 'down', 'left', 'right']

            # Epsilon-Greedy Strategy: Explore or Exploit
            if random.random() < self.exploration_rate:
                # Explore: Try a random direction.
                decision = random.choice(possible_moves)
            else:
                # Exploit: Choose the best-known move from this position.
                # The key combines the current map and player coordinates.
                best_move = max(possible_moves, key=lambda move: self.q_table.get((state_key, move), 0))
                decision = best_move

        # --- 3. Reset the Timer ---
        if decision is not None:
            self.decision_timer = self.decision_cooldown
            
        return decision
            
    def get_future_position(self, current_pos, move):
        x, y = current_pos
        if move == 'up':
            y -= self.walk_speed
        elif move == 'down':
            y += self.walk_speed
        elif move == 'left':
            x -= self.walk_speed
        elif move == 'right':
            x += self.walk_speed
        return (x, y)

    def check_collision(self, future_pos, barriers):
        future_rect = self.player_rect.copy()
        future_rect.center = future_pos
        
        if future_rect.collidelist(barriers) == -1:
            return False  # No collision
        else:
            return True   # Collision!
    def learn(self, last_state, action_taken, new_state, transport_flag):
        
        """Updates the map-aware Q-table based on the outcome of an action."""
        state_tensor = torch.FloatTensor(last_state['player_pos']).unsqueeze(0).to(device)
        new_state_tensor = torch.FloatTensor(new_state['player_pos']).unsqueeze(0).to(device)
        if action_taken is None or last_state is None or new_state is None:
            return

        # --- 1. Calculate Reward ---
        reward = 0
        if transport_flag:
            door_pos = new_state['player_pos']
            if door_pos in self.visited_doors:
                reward = -50
            else:
                reward = 100
                self.visited_doors.add(door_pos)
        elif new_state['player_pos'] == last_state['player_pos']:
            reward = -25
        else:
            reward = -1

        # --- 2. Update Q-Table with Map-Aware Keys ---
        # Create the key for the state BEFORE the action was taken.
        state_key = (last_state['current_stage'], last_state['player_pos'])
        # Create the key for the state AFTER the action was taken.
        new_state_key = (new_state['current_stage'], new_state['player_pos'])
        
        old_value = self.q_table.get((state_key, action_taken), 0)
        
        # Find the best possible score from the new state.
        future_optimal_value = max([self.q_table.get((new_state_key, move), 0) for move in ['up','down','left','right']], default=0)
        
        # Q-learning formula
        new_value = old_value + self.learning_rate * (reward + self.discount_factor * future_optimal_value - old_value)
        
        # Update the knowledge base with the specific state key.
        self.q_table[(state_key, action_taken)] = new_value

        # --- 3. Decay Learning Parameters ---
        if self.learning_rate > self.min_learning_rate:
            self.learning_rate *= self.learning_rate_decay
    def save_q_table(self):
        """Saves the current Q-table to a file."""
        # We need to convert the tuple keys to strings for JSON
        q_table_str_keys = {str(k): v for k, v in self.q_table.items()}
        
        try:
            with open(self.q_table_file, 'w') as f:
                json.dump(q_table_str_keys, f, indent=4)
            print(f"AI KNOWLEDGE: Q-table saved to {self.q_table_file}")
        except Exception as e:
            print(f"Error saving Q-table: {e}")        