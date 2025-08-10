import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random

class GridWorld:
    """Simple GridWorld environment for SARSA demonstration"""
    
    def __init__(self, width=5, height=5, start=(0,0), goal=(4,4), obstacles=None):
        self.width = width
        self.height = height
        self.start = start
        self.goal = goal
        self.obstacles = obstacles or [(2,2), (3,2)]
        self.state = start
        
        # Actions: 0=up, 1=right, 2=down, 3=left
        self.actions = [(-1,0), (0,1), (1,0), (0,-1)]
        self.n_actions = len(self.actions)
        
    def reset(self):
        """Reset environment to start state"""
        self.state = self.start
        return self.state
    
    def step(self, action):
        """Take action and return next_state, reward, done"""
        if self.state == self.goal:
            return self.state, 0, True
        
        # Calculate next position
        dx, dy = self.actions[action]
        next_x = max(0, min(self.height-1, self.state[0] + dx))
        next_y = max(0, min(self.width-1, self.state[1] + dy))
        next_state = (next_x, next_y)
        
        # Check for obstacles
        if next_state in self.obstacles:
            next_state = self.state  # Stay in place
        
        # Calculate reward
        if next_state == self.goal:
            reward = 10
        elif next_state in self.obstacles:
            reward = -1
        else:
            reward = -0.1  # Small penalty for each step
        
        done = (next_state == self.goal)
        self.state = next_state
        
        return next_state, reward, done
    
    def get_valid_actions(self, state):
        """Get list of valid actions from current state"""
        return list(range(self.n_actions))

class SARSAAgent:
    """SARSA Agent Implementation"""
    
    def __init__(self, n_actions, learning_rate=0.1, discount_factor=0.95, 
                 epsilon=0.1, epsilon_decay=0.995, min_epsilon=0.01):
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        # Q-table: defaultdict for automatic initialization
        self.q_table = defaultdict(lambda: np.zeros(n_actions))
        
        # Statistics tracking
        self.episode_rewards = []
        self.episode_lengths = []
    
    def get_action(self, state):
        """Epsilon-greedy action selection"""
        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        else:
            return np.argmax(self.q_table[state])
    
    def update_q_value(self, state, action, reward, next_state, next_action):
        """SARSA Q-value update"""
        current_q = self.q_table[state][action]
        next_q = self.q_table[next_state][next_action]
        
        # SARSA update rule
        td_target = reward + self.gamma * next_q
        td_error = td_target - current_q
        self.q_table[state][action] += self.lr * td_error
        
        return abs(td_error)  # Return TD error for analysis
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
    
    def get_policy(self):
        """Extract greedy policy from Q-table"""
        policy = {}
        for state in self.q_table:
            policy[state] = np.argmax(self.q_table[state])
        return policy

def train_sarsa_agent(env, agent, n_episodes=1000, max_steps=100):
    """Training loop for SARSA agent"""
    
    td_errors = []
    
    for episode in range(n_episodes):
        state = env.reset()
        action = agent.get_action(state)
        
        episode_reward = 0
        episode_td_errors = []
        
        for step in range(max_steps):
            # Take action and observe result
            next_state, reward, done = env.step(action)
            
            if done:
                # Terminal state update
                td_error = agent.update_q_value(state, action, reward, 
                                              next_state, 0)  # No next action
                episode_reward += reward
                break
            else:
                # Get next action using current policy
                next_action = agent.get_action(next_state)
                
                # SARSA update
                td_error = agent.update_q_value(state, action, reward, 
                                              next_state, next_action)
                
                # Move to next state-action pair
                state = next_state
                action = next_action
                episode_reward += reward
                episode_td_errors.append(td_error)
        
        # Record statistics
        agent.episode_rewards.append(episode_reward)
        agent.episode_lengths.append(step + 1)
        td_errors.extend(episode_td_errors)
        
        # Decay exploration
        agent.decay_epsilon()
        
        # Progress logging
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(agent.episode_rewards[-100:])
            print(f"Episode {episode + 1}, Avg Reward: {avg_reward:.2f}, "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    return td_errors

def compare_sarsa_qlearning(env, n_episodes=500):
    """Compare SARSA with Q-Learning on the same environment"""
    
    # SARSA Agent
    sarsa_agent = SARSAAgent(env.n_actions, epsilon=0.1)
    
    # Simple Q-Learning implementation for comparison
    class QLearningAgent(SARSAAgent):
        def __init__(self, n_actions, goal_state, **kwargs):
            super().__init__(n_actions, **kwargs)
            self.goal_state = goal_state
            
        def update_q_value(self, state, action, reward, next_state, next_action=None):
            """Q-Learning update (off-policy)"""
            current_q = self.q_table[state][action]
            
            # For terminal states, next_q should be 0
            if next_state == self.goal_state:
                next_q = 0.0
            else:
                # Use max Q-value for next state (greedy)
                next_q = np.max(self.q_table[next_state]) if len(self.q_table[next_state]) > 0 else 0.0
            
            td_target = reward + self.gamma * next_q
            td_error = td_target - current_q
            self.q_table[state][action] += self.lr * td_error
            
            return abs(td_error)
    
    qlearning_agent = QLearningAgent(env.n_actions, env.goal, epsilon=0.1)
    
    # Train both agents
    print("Training SARSA Agent...")
    env_sarsa = GridWorld()
    train_sarsa_agent(env_sarsa, sarsa_agent, n_episodes)
    
    print("\nTraining Q-Learning Agent...")
    env_qlearning = GridWorld()
    # Modified training for Q-Learning (doesn't need next_action)
    for episode in range(n_episodes):
        state = env_qlearning.reset()
        episode_reward = 0
        
        for step in range(100):
            action = qlearning_agent.get_action(state)
            next_state, reward, done = env_qlearning.step(action)
            
            qlearning_agent.update_q_value(state, action, reward, next_state)
            
            state = next_state
            episode_reward += reward
            
            if done:
                break
        
        qlearning_agent.episode_rewards.append(episode_reward)
        qlearning_agent.episode_lengths.append(step + 1)  # Track episode lengths
        qlearning_agent.decay_epsilon()
        
        # Progress logging
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(qlearning_agent.episode_rewards[-100:])
            print(f"Episode {episode + 1}, Avg Reward: {avg_reward:.2f}, "
                  f"Epsilon: {qlearning_agent.epsilon:.3f}")
    
    return sarsa_agent, qlearning_agent

def visualize_results(sarsa_agent, qlearning_agent=None):
    """Visualize training results and learned policies"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot learning curves
    window = min(50, len(sarsa_agent.episode_rewards))  # Adjust window size
    if window > 0:
        sarsa_smoothed = np.convolve(sarsa_agent.episode_rewards, 
                                    np.ones(window)/window, mode='valid')
        axes[0,0].plot(sarsa_smoothed, label='SARSA', color='blue')
    
    if qlearning_agent and len(qlearning_agent.episode_rewards) > 0:
        window_q = min(window, len(qlearning_agent.episode_rewards))
        if window_q > 0:
            qlearning_smoothed = np.convolve(qlearning_agent.episode_rewards, 
                                           np.ones(window_q)/window_q, mode='valid')
            axes[0,0].plot(qlearning_smoothed, label='Q-Learning', color='red')
    
    axes[0,0].set_title('Learning Curves (Smoothed)')
    axes[0,0].set_xlabel('Episode')
    axes[0,0].set_ylabel('Average Reward')
    axes[0,0].legend()
    axes[0,0].grid(True)
    
    # Plot episode lengths
    if len(sarsa_agent.episode_lengths) > 0:
        window_len = min(window, len(sarsa_agent.episode_lengths))
        if window_len > 0:
            sarsa_lengths_smoothed = np.convolve(sarsa_agent.episode_lengths, 
                                               np.ones(window_len)/window_len, mode='valid')
            axes[0,1].plot(sarsa_lengths_smoothed, color='blue', label='SARSA')
    
    if qlearning_agent and len(qlearning_agent.episode_lengths) > 0:
        window_len_q = min(window, len(qlearning_agent.episode_lengths))
        if window_len_q > 0:
            qlearning_lengths_smoothed = np.convolve(qlearning_agent.episode_lengths, 
                                                   np.ones(window_len_q)/window_len_q, mode='valid')
            axes[0,1].plot(qlearning_lengths_smoothed, color='red', label='Q-Learning')
    
    axes[0,1].set_title('Episode Lengths (Smoothed)')
    axes[0,1].set_xlabel('Episode')
    axes[0,1].set_ylabel('Steps to Goal')
    axes[0,1].legend()
    axes[0,1].grid(True)
    
    # Visualize SARSA policy
    env = GridWorld()
    policy = sarsa_agent.get_policy()
    policy_grid = np.zeros((env.height, env.width))
    
    for state, action in policy.items():
        if state != env.goal:
            policy_grid[state] = action
    
    im1 = axes[1,0].imshow(policy_grid, cmap='viridis')
    axes[1,0].set_title('SARSA Learned Policy')
    
    # Add arrows to show policy
    arrow_symbols = ['↑', '→', '↓', '←']
    for i in range(env.height):
        for j in range(env.width):
            if (i, j) == env.goal:
                axes[1,0].text(j, i, 'G', ha='center', va='center', 
                             color='red', fontsize=12, fontweight='bold')
            elif (i, j) in env.obstacles:
                axes[1,0].text(j, i, 'X', ha='center', va='center', 
                             color='white', fontsize=12, fontweight='bold')
            elif (i, j) in policy:
                action = policy[(i, j)]
                axes[1,0].text(j, i, arrow_symbols[action], ha='center', va='center', 
                             color='white', fontsize=10, fontweight='bold')
    
    # Q-values heatmap
    if qlearning_agent:
        q_policy = qlearning_agent.get_policy()
        q_policy_grid = np.zeros((env.height, env.width))
        
        for state, action in q_policy.items():
            if state != env.goal:
                q_policy_grid[state] = action
        
        im2 = axes[1,1].imshow(q_policy_grid, cmap='viridis')
        axes[1,1].set_title('Q-Learning Learned Policy')
        
        for i in range(env.height):
            for j in range(env.width):
                if (i, j) == env.goal:
                    axes[1,1].text(j, i, 'G', ha='center', va='center', 
                                 color='red', fontsize=12, fontweight='bold')
                elif (i, j) in env.obstacles:
                    axes[1,1].text(j, i, 'X', ha='center', va='center', 
                                 color='white', fontsize=12, fontweight='bold')
                elif (i, j) in q_policy:
                    action = q_policy[(i, j)]
                    axes[1,1].text(j, i, arrow_symbols[action], ha='center', va='center', 
                                 color='white', fontsize=10, fontweight='bold')
    else:
        # Show Q-values for SARSA
        max_q_values = np.zeros((env.height, env.width))
        for i in range(env.height):
            for j in range(env.width):
                state = (i, j)
                if state in sarsa_agent.q_table:
                    max_q_values[i, j] = np.max(sarsa_agent.q_table[state])
        
        im2 = axes[1,1].imshow(max_q_values, cmap='coolwarm')
        axes[1,1].set_title('Max Q-Values (SARSA)')
        plt.colorbar(im2, ax=axes[1,1])
    
    plt.tight_layout()
    plt.show()

# Example usage and demonstration
if __name__ == "__main__":
    print("=== SARSA Demonstration ===\n")
    
    # Create environment
    env = GridWorld(width=5, height=5, obstacles=[(2,2), (3,2), (1,3)])
    
    # Train SARSA agent
    print("Training SARSA Agent...")
    sarsa_agent = SARSAAgent(env.n_actions, learning_rate=0.1, epsilon=0.1)
    td_errors = train_sarsa_agent(env, sarsa_agent, n_episodes=800)
    
    print(f"\nTraining completed!")
    print(f"Final average reward (last 100 episodes): "
          f"{np.mean(sarsa_agent.episode_rewards[-100:]):.2f}")
    print(f"Final epsilon: {sarsa_agent.epsilon:.3f}")
    
    # Compare with Q-Learning
    print("\n=== Comparing SARSA vs Q-Learning ===")
    sarsa_comp, qlearning_comp = compare_sarsa_qlearning(env, n_episodes=500)
    
    # Visualize results
    visualize_results(sarsa_comp, qlearning_comp)
    
    # Analyze learned policy
    policy = sarsa_agent.get_policy()
    print(f"\nLearned SARSA Policy:")
    action_names = ['Up', 'Right', 'Down', 'Left']
    for state, action in sorted(policy.items()):
        if state != env.goal:
            print(f"State {state}: {action_names[action]}")