import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.nn import functional as F

class DecisionTransformer(nn.Module):
    def __init__(self, state_dim, action_dim, max_length, embed_dim=128, num_layers=3, num_heads=4):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_length = max_length
        self.embed_dim = embed_dim
        
        # Token embeddings
        self.state_embedding = nn.Linear(state_dim, embed_dim)
        self.action_embedding = nn.Linear(action_dim, embed_dim)
        self.return_embedding = nn.Linear(1, embed_dim)
        
        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, max_length * 3, embed_dim))
        
        # Transformer - use even number of heads to avoid warning
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,  # Changed to 4 (even number)
            dim_feedforward=embed_dim * 4,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output head
        self.action_head = nn.Linear(embed_dim, action_dim)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)
    
    def forward(self, states, actions, returns_to_go, timesteps):
        batch_size, seq_len = states.shape[0], states.shape[1]
        
        # Embed each modality
        state_embeddings = self.state_embedding(states)
        action_embeddings = self.action_embedding(actions)
        return_embeddings = self.return_embedding(returns_to_go.unsqueeze(-1))
        
        # Add positional embeddings
        pos_len = min(seq_len * 3, self.pos_embedding.shape[1])
        time_embeddings = self.pos_embedding[:, :pos_len, :].repeat(batch_size, 1, 1)
        
        # Interleave tokens: (return, state, action, return, state, action, ...)
        stacked_inputs = torch.stack([
            return_embeddings, state_embeddings, action_embeddings
        ], dim=1).permute(0, 2, 1, 3).reshape(batch_size, 3 * seq_len, self.embed_dim)
        
        # Truncate if necessary
        stacked_inputs = stacked_inputs[:, :pos_len, :]
        stacked_inputs = stacked_inputs + time_embeddings
        
        # Create causal mask
        seq_length = stacked_inputs.shape[1]
        mask = torch.tril(torch.ones(seq_length, seq_length)).to(self.device)
        mask = mask.masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, 0.0)
        
        # Pass through transformer
        transformer_outputs = self.transformer(stacked_inputs, mask=mask)
        
        # Extract action tokens (every 3rd token starting from index 2)
        action_outputs = transformer_outputs[:, 2::3, :]
        
        # Predict actions
        action_preds = self.action_head(action_outputs)
        
        return action_preds
    
    def train_model(self, trajectories, epochs=50, batch_size=32, learning_rate=1e-4):
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        losses = []
        
        # Filter out empty trajectories
        trajectories = [traj for traj in trajectories if len(traj['states']) > 1]
        
        for epoch in range(epochs):
            epoch_losses = []
            
            # Shuffle trajectories
            np.random.shuffle(trajectories)
            
            for i in range(0, len(trajectories), batch_size):
                batch_trajectories = trajectories[i:i+batch_size]
                
                try:
                    # Prepare batch data
                    batch_states, batch_actions, batch_returns, batch_timesteps, batch_masks = self._prepare_batch(batch_trajectories)
                    
                    # Forward pass
                    action_preds = self.forward(batch_states, batch_actions, batch_returns, batch_timesteps)
                    
                    # Prepare targets - shift actions by 1 for next action prediction
                    # Only use valid positions for loss calculation
                    valid_positions = batch_masks[:, 1:]  # Skip first timestep
                    
                    if valid_positions.sum() == 0:
                        continue
                    
                    # Get target actions (next actions in sequence)
                    target_actions = torch.argmax(batch_actions[:, 1:], dim=-1)  # Convert one-hot to indices
                    
                    # Flatten for loss calculation, only include valid positions
                    pred_flat = action_preds[:, :-1][valid_positions]  # Remove last prediction
                    target_flat = target_actions[valid_positions]
                    
                    # Calculate loss
                    loss = F.cross_entropy(pred_flat, target_flat)
                    
                    # Backward pass
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)  # Gradient clipping
                    optimizer.step()
                    
                    epoch_losses.append(loss.item())
                
                except Exception as e:
                    print(f"Error in batch {i}: {e}")
                    continue
            
            if epoch_losses:
                avg_loss = np.mean(epoch_losses)
                losses.append(avg_loss)
                
                if epoch % 10 == 0:
                    print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
        
        return losses
    
    def _prepare_batch(self, trajectories):
        max_len = min(self.max_length, max(len(traj['states']) for traj in trajectories))
        batch_size = len(trajectories)
        
        batch_states = torch.zeros(batch_size, max_len, self.state_dim)
        batch_actions = torch.zeros(batch_size, max_len, self.action_dim)
        batch_returns = torch.zeros(batch_size, max_len)
        batch_timesteps = torch.zeros(batch_size, max_len)
        batch_masks = torch.zeros(batch_size, max_len, dtype=torch.bool)  # Track valid positions
        
        for i, traj in enumerate(trajectories):
            states = np.array(traj['states'][:max_len])
            actions = traj['actions'][:max_len-1]  # Actions are one less than states
            returns = traj['returns_to_go'][:max_len]
            
            # Pad sequences
            seq_len = len(states)
            batch_states[i, :seq_len] = torch.FloatTensor(states)
            batch_returns[i, :seq_len] = torch.FloatTensor(returns)
            batch_timesteps[i, :seq_len] = torch.arange(seq_len)
            batch_masks[i, :seq_len] = True  # Mark valid positions
            
            # One-hot encode actions
            for j, action in enumerate(actions):
                if j < max_len - 1:  # Leave room for shifted targets
                    batch_actions[i, j, action] = 1
        
        return (batch_states.to(self.device), 
                batch_actions.to(self.device),
                batch_returns.to(self.device),
                batch_timesteps.to(self.device),
                batch_masks.to(self.device))
    
    def generate_path(self, env, target_return, max_steps=50):
        self.eval()
        
        states = [env.start]
        actions = []
        returns_to_go = [target_return]
        current_pos = env.start
        
        with torch.no_grad():
            for step in range(max_steps):
                if current_pos == env.goal:
                    break
                
                # Prepare input
                seq_len = min(len(states), self.max_length)
                input_states = torch.FloatTensor(states[-seq_len:]).unsqueeze(0).to(self.device)
                input_returns = torch.FloatTensor(returns_to_go[-seq_len:]).unsqueeze(0).to(self.device)
                
                # Pad actions for transformer input
                input_actions = torch.zeros(1, seq_len, self.action_dim).to(self.device)
                if len(actions) > 0:
                    for i, action in enumerate(actions[-seq_len:]):
                        if i < seq_len - 1:
                            input_actions[0, i, action] = 1
                
                timesteps = torch.arange(seq_len).unsqueeze(0).to(self.device)
                
                try:
                    # Predict next action
                    action_preds = self.forward(input_states, input_actions, input_returns, timesteps)
                    action_probs = F.softmax(action_preds[0, -1], dim=0)
                    action = torch.multinomial(action_probs, 1).item()
                    
                    # Take action in environment
                    next_pos, reward = env.step(current_pos, action)
                    
                    states.append(next_pos)
                    actions.append(action)
                    returns_to_go.append(returns_to_go[-1] + reward)
                    current_pos = next_pos
                    
                except Exception as e:
                    print(f"Error generating path at step {step}: {e}")
                    # Take random action as fallback
                    action = np.random.randint(4)
                    next_pos, reward = env.step(current_pos, action)
                    states.append(next_pos)
                    actions.append(action)
                    returns_to_go.append(returns_to_go[-1] + reward)
                    current_pos = next_pos
        
        return states, returns_to_go[-1]