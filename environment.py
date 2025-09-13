import numpy as np
import heapq
from collections import deque

class GridWorld:
    def __init__(self, size, obstacles, start, goal):
        self.size = size
        self.obstacles = set(map(tuple, obstacles))
        self.start = tuple(start)
        self.goal = tuple(goal)
        
        # Actions: up, right, down, left
        self.actions = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    
    def is_valid_pos(self, pos):
        x, y = pos
        return (0 <= x < self.size and 
                0 <= y < self.size and 
                pos not in self.obstacles)
    
    def step(self, pos, action):
        dx, dy = self.actions[action]
        next_pos = (pos[0] + dx, pos[1] + dy)
        
        if self.is_valid_pos(next_pos):
            reward = 0 if next_pos == self.goal else -1
            return next_pos, reward
        else:
            # Invalid move, stay in place with penalty
            return pos, -1
    
    def generate_random_trajectories(self, num_trajectories, max_steps=50):
        trajectories = []
        
        for _ in range(num_trajectories):
            states = [self.start]
            actions = []
            rewards = []
            current_pos = self.start
            
            for step in range(max_steps):
                if current_pos == self.goal:
                    break
                
                # Random action
                action = np.random.randint(4)
                next_pos, reward = self.step(current_pos, action)
                
                states.append(next_pos)
                actions.append(action)
                rewards.append(reward)
                current_pos = next_pos
            
            # Calculate returns-to-go
            returns_to_go = []
            cumulative_return = sum(rewards)
            returns_to_go.append(cumulative_return)
            
            for reward in rewards:
                cumulative_return -= reward
                returns_to_go.append(cumulative_return)
            
            trajectories.append({
                'states': states,
                'actions': actions,
                'rewards': rewards,
                'returns_to_go': returns_to_go
            })
        
        return trajectories
    
    def find_optimal_path(self):
        # A* pathfinding
        heap = [(0, 0, self.start, [self.start])]
        visited = set()
        
        while heap:
            f_score, g_score, current, path = heapq.heappop(heap)
            
            if current in visited:
                continue
            
            visited.add(current)
            
            if current == self.goal:
                return path
            
            for action in range(4):
                next_pos, _ = self.step(current, action)
                
                if next_pos not in visited and next_pos != current:
                    new_g_score = g_score + 1
                    h_score = abs(next_pos[0] - self.goal[0]) + abs(next_pos[1] - self.goal[1])
                    f_score = new_g_score + h_score
                    
                    heapq.heappush(heap, (f_score, new_g_score, next_pos, path + [next_pos]))
        
        return None  # No path found