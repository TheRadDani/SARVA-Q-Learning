import numpy as np
import random

GRID_WIDTH, GRID_HEIGHT = 5, 5
ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
Q_TABLE = np.zeros((GRID_WIDTH, GRID_HEIGHT, len(ACTIONS)))
START_STATE = (0, 0)
GOAL_STATE = (4, 4)
PIT_STATE = (2, 2)
WALLS = [(1, 2), (2, 1), (3, 2)]

ALPHA = 0.1  # Learning rate
GAMMA = 0.9  # Discount factor
EPSILON = 0.1  # Epsilon for epsilon-greedy policy
NUM_EPISODES = 1000

def get_action(state):
    """
        Epsilon-greedy action selection
    """
    if random.uniform(0, 1) < EPSILON:
        return random.choice(ACTIONS) #explore
    else:
        q_values = Q_TABLE[state[0], state[1], :]
        return ACTIONS[np.argmax(q_values)] # Exploit

def get_next_state_reward(state, action):
    """
    Simulates the environment's response to an action.
    """
    X, y = state
    next_x, next_y = X, y
    reward = -1  # Default reward for each step

    if action == 'UP':
        next_x = max(0, X - 1)
    elif action == 'DOWN':
        next_x = min(GRID_WIDTH - 1, X + 1)
    elif action == 'LEFT':
        next_y = max(0, y - 1)
    elif action == 'RIGHT':
        next_y = min(GRID_HEIGHT - 1, y + 1)
    next_state = (next_x, next_y)

    # Check for walls
    if next_state in WALLS:
        next_state = state  # Stay in the same state if hitting a wall
    
    # Check for goal state or pit state
    if next_state == GOAL_STATE:
        reward = 10  # Reward for reaching the goal
    elif next_state == PIT_STATE:
        reward = -10  # Penalty for falling into the pit
    
    return next_state, reward

def sarsa_training():
    """
    Main Sarsa training loop.
    """
    for episode in range(NUM_EPISODES):
        state = START_STATE
        action = get_action(state)

    while state != GOAL_STATE and state != PIT_STATE:
        next_state, reward = get_next_state_reward(state, action)
        next_action = get_action(next_state)

        # Sarsa update rule
        current_q = Q_TABLE[state[0], state[1], ACTIONS.index(action)]
        next_q = Q_TABLE[next_state[0], next_state[1], ACTIONS.index(next_action)]

        new_q = current_q + ALPHA * (reward + GAMMA * next_q - current_q)
        Q_TABLE[state[0], state[1], ACTIONS.index(action)] = new_q
        
        # Update state and action for next iteration
        state = next_state
        action = next_action
    
    if (episode + 1) % 100 == 0:
        print(f"Episode {episode + 1} finished.")

# Run the training
sarsa_training()
print("\nTraining complete. Q-table has been updated.")