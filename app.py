from flask import Flask, render_template, request, jsonify
import numpy as np
import json
import os
from decision_transformer import DecisionTransformer
from environment import GridWorld
import torch

app = Flask(__name__)

# Global variables to store model and environment
current_model = None
current_env = None
training_data = []
MODEL_PATH = "trained_model.pth"
ENV_PATH = "environment.json"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/create_environment', methods=['POST'])
def create_environment():
    global current_env
    data = request.json
    grid_size = data['grid_size']
    obstacles = data['obstacles']
    start = tuple(data['start'])
    goal = tuple(data['goal'])
    
    current_env = GridWorld(grid_size, obstacles, start, goal)
    
    # Save environment configuration
    env_config = {
        'grid_size': grid_size,
        'obstacles': obstacles,
        'start': list(start),
        'goal': list(goal)
    }
    
    with open(ENV_PATH, 'w') as f:
        json.dump(env_config, f)
    
    return jsonify({
        'success': True,
        'message': 'Environment created successfully'
    })

@app.route('/generate_data', methods=['POST'])
def generate_data():
    global current_env, training_data
    
    if current_env is None:
        return jsonify({'success': False, 'message': 'No environment created'})
    
    data = request.json
    num_trajectories = data.get('num_trajectories', 1000)
    
    # Generate random walk trajectories
    training_data = current_env.generate_random_trajectories(num_trajectories)
    
    return jsonify({
        'success': True,
        'message': f'Generated {len(training_data)} trajectories',
        'num_trajectories': len(training_data)
    })

@app.route('/train_model', methods=['POST'])
def train_model():
    global current_model, training_data, current_env
    
    if not training_data or current_env is None:
        return jsonify({'success': False, 'message': 'No training data or environment'})
    
    data = request.json
    epochs = data.get('epochs', 50)
    
    # Initialize model
    state_dim = 2  # (x, y) coordinates
    action_dim = 4  # 4 possible actions
    current_model = DecisionTransformer(
        state_dim=state_dim,
        action_dim=action_dim,
        max_length=20,
        embed_dim=128
    )
    
    # Train model
    losses = current_model.train_model(training_data, epochs=epochs)
    
    # Save the trained model
    torch.save({
        'model_state_dict': current_model.state_dict(),
        'model_config': {
            'state_dim': state_dim,
            'action_dim': action_dim,
            'max_length': 20,
            'embed_dim': 128
        }
    }, MODEL_PATH)
    
    return jsonify({
        'success': True,
        'message': f'Model trained and saved! You can now generate multiple paths without retraining.',
        'losses': losses[-10:]  # Return last 10 losses
    })

@app.route('/load_model', methods=['POST'])
def load_model():
    global current_model, current_env
    
    # Check if saved model exists
    if not os.path.exists(MODEL_PATH):
        return jsonify({'success': False, 'message': 'No saved model found. Please train first.'})
    
    # Load environment if it exists
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, 'r') as f:
            env_config = json.load(f)
        
        current_env = GridWorld(
            env_config['grid_size'],
            env_config['obstacles'],
            tuple(env_config['start']),
            tuple(env_config['goal'])
        )
    else:
        return jsonify({'success': False, 'message': 'No saved environment found.'})
    
    # Load model
    try:
        checkpoint = torch.load(MODEL_PATH, map_location='cpu')
        config = checkpoint['model_config']
        
        current_model = DecisionTransformer(
            state_dim=config['state_dim'],
            action_dim=config['action_dim'],
            max_length=config['max_length'],
            embed_dim=config['embed_dim']
        )
        
        current_model.load_state_dict(checkpoint['model_state_dict'])
        current_model.eval()
        
        return jsonify({
            'success': True,
            'message': 'Model and environment loaded successfully! You can generate paths now.',
            'environment': env_config
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error loading model: {str(e)}'})

@app.route('/check_model_status', methods=['GET'])
def check_model_status():
    global current_model, current_env
    
    model_trained = current_model is not None
    model_saved = os.path.exists(MODEL_PATH)
    env_created = current_env is not None
    env_saved = os.path.exists(ENV_PATH)
    
    return jsonify({
        'model_trained': model_trained,
        'model_saved': model_saved,
        'env_created': env_created,
        'env_saved': env_saved
    })

@app.route('/generate_path', methods=['POST'])
def generate_path():
    global current_model, current_env
    
    if current_model is None or current_env is None:
        return jsonify({'success': False, 'message': 'Model or environment not ready. Try loading saved model first.'})
    
    data = request.json
    target_return = data.get('target_return', -5)
    
    # Generate path using trained model
    path, actual_return = current_model.generate_path(current_env, target_return)
    
    return jsonify({
        'success': True,
        'path': path,
        'actual_return': actual_return,
        'path_length': len(path)
    })

@app.route('/get_optimal_path', methods=['POST'])
def get_optimal_path():
    global current_env
    
    if current_env is None:
        return jsonify({'success': False, 'message': 'No environment created'})
    
    # Use A* to find optimal path
    path = current_env.find_optimal_path()
    
    if path:
        return jsonify({
            'success': True,
            'path': path,
            'length': len(path) - 1  # Don't count start position
        })
    else:
        return jsonify({
            'success': False,
            'message': 'No path found'
        })

if __name__ == '__main__':
    app.run(debug=True, port=5000)