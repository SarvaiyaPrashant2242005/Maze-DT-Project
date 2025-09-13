# Decision Transformer Grid World

A web-based implementation of Decision Transformer for pathfinding in grid worlds. This project demonstrates the key concepts from the "Decision Transformer: Reinforcement Learning via Sequence Modeling" paper in an interactive, easy-to-understand format.

## Features

- **Interactive Grid Creation**: Click to create obstacles, set start/goal positions
- **Data Generation**: Generate random walk trajectories for training
- **Decision Transformer Training**: Train a transformer model on trajectory sequences
- **Path Generation**: Generate paths conditioned on different target returns
- **Visualization**: Compare generated paths with optimal paths

## Installation

1. Clone or download the project files
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Flask application:
   ```bash
   python app.py
   ```

4. Open your browser and go to `http://localhost:5000`

## How to Use

1. **Create Environment**: 
   - Adjust grid size, start position (S), and goal position (G)
   - Click on grid cells to add/remove obstacles (black squares)
   - Click "Create Environment"

2. **Generate Training Data**:
   - Set the number of random trajectories (1000-5000 recommended)
   - Click "Generate Data" to create training examples

3. **Train Model**:
   - Set training epochs (50-100 recommended)
   - Click "Train Decision Transformer"
   - Wait for training to complete

4. **Generate Paths**:
   - Set target return (more negative = shorter paths preferred)
   - Click "Generate Path" to see AI-generated path (yellow)
   - Click "Show Optimal Path" to see A* optimal path (purple)

## Key Concepts Demonstrated

- **Sequence Modeling**: The transformer learns from sequences of (return-to-go, state, action)
- **Conditional Generation**: Different target returns produce different path qualities
- **No Value Function**: Unlike traditional RL, no explicit value function is learned
- **Credit Assignment**: The attention mechanism handles long-term dependencies

## Technical Details

- **Frontend**: HTML, CSS, JavaScript with interactive grid visualization
- **Backend**: Flask API handling model training and path generation
- **Model**: Simplified transformer architecture with causal masking
- **Environment**: Grid world with configurable obstacles and positions

## File Structure

```
project/
├── app.py                    # Flask backend server
├── decision_transformer.py  # Transformer model implementation
├── environment.py           # Grid world environment logic
├── templates/
│   └── index.html           # Main web interface
├── static/
│   ├── style.css           # Styling
│   └── script.js           # Frontend JavaScript
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Educational Value

This project helps understand:
- How transformers can be applied to sequential decision making
- The difference between traditional RL and sequence modeling approaches
- How conditioning on desired outcomes (returns) affects behavior
- The relationship between target returns and path quality

Perfect for students, researchers, and practitioners interested in the intersection of NLP and reinforcement learning!

