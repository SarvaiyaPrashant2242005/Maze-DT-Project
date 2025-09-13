class GridWorldApp {
    constructor() {
        this.gridSize = 8;
        this.obstacles = new Set();
        this.start = [0, 0];
        this.goal = [7, 7];
        this.currentPath = [];
        this.optimalPath = [];
        this.isEnvironmentCreated = false;
        this.isModelTrained = false;
        
        this.initializeEventListeners();
        this.createGrid();
        this.checkModelStatus();
    }
    
    initializeEventListeners() {
        document.getElementById('createEnvBtn').addEventListener('click', () => this.createEnvironment());
        document.getElementById('generateDataBtn').addEventListener('click', () => this.generateData());
        document.getElementById('trainBtn').addEventListener('click', () => this.trainModel());
        document.getElementById('generatePathBtn').addEventListener('click', () => this.generatePath());
        document.getElementById('showOptimalBtn').addEventListener('click', () => this.showOptimalPath());
        document.getElementById('loadModelBtn').addEventListener('click', () => this.loadModel());
        
        // Update grid when size changes
        document.getElementById('gridSize').addEventListener('change', (e) => {
            this.gridSize = parseInt(e.target.value);
            this.obstacles.clear();
            this.updateStartGoalPositions();
            this.createGrid();
        });
    }
    
    async checkModelStatus() {
        try {
            const response = await fetch('/check_model_status');
            const status = await response.json();
            
            const statusDiv = document.getElementById('modelStatus');
            let statusText = '';
            
            if (status.model_saved && status.env_saved) {
                statusText = '<span class="status-success">✓ Trained model available</span><br>';
                statusText += '<span class="status-info">Click "Load Saved Model" to use it</span>';
            } else {
                statusText = '<span class="status-warning">No saved model found</span><br>';
                statusText += '<span class="status-info">Complete training steps 1-3 first</span>';
            }
            
            if (status.model_trained && status.env_created) {
                statusText += '<br><span class="status-success">✓ Current session ready</span>';
                this.isModelTrained = true;
                this.isEnvironmentCreated = true;
            }
            
            statusDiv.innerHTML = statusText;
            
        } catch (error) {
            document.getElementById('modelStatus').innerHTML = 
                '<span class="status-error">Error checking status</span>';
        }
    }
    
    async loadModel() {
        this.showLoading(true);
        
        try {
            const response = await fetch('/load_model', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({})
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.isModelTrained = true;
                this.isEnvironmentCreated = true;
                
                // Update environment display
                if (data.environment) {
                    this.gridSize = data.environment.grid_size;
                    this.start = data.environment.start;
                    this.goal = data.environment.goal;
                    this.obstacles.clear();
                    
                    data.environment.obstacles.forEach(obs => {
                        this.obstacles.add(`${obs[0]},${obs[1]}`);
                    });
                    
                    // Update UI
                    document.getElementById('gridSize').value = this.gridSize;
                    document.getElementById('startPos').value = `${this.start[0]},${this.start[1]}`;
                    document.getElementById('goalPos').value = `${this.goal[0]},${this.goal[1]}`;
                    
                    this.createGrid();
                }
                
                this.updateResults(data.message, 'success');
                this.checkModelStatus();
            } else {
                this.updateResults(`Error: ${data.message}`, 'error');
            }
        } catch (error) {
            this.updateResults(`Error: ${error.message}`, 'error');
        } finally {
            this.showLoading(false);
        }
    }
    
    updateStartGoalPositions() {
        this.start = [0, 0];
        this.goal = [this.gridSize - 1, this.gridSize - 1];
        document.getElementById('startPos').value = `0,0`;
        document.getElementById('goalPos').value = `${this.gridSize - 1},${this.gridSize - 1}`;
    }
    
    createGrid() {
        const gridCanvas = document.getElementById('gridCanvas');
        gridCanvas.innerHTML = '';
        gridCanvas.style.gridTemplateColumns = `repeat(${this.gridSize}, 1fr)`;
        
        for (let i = 0; i < this.gridSize; i++) {
            for (let j = 0; j < this.gridSize; j++) {
                const cell = document.createElement('div');
                cell.className = 'grid-cell';
                cell.dataset.row = i;
                cell.dataset.col = j;
                
                cell.addEventListener('click', () => this.toggleObstacle(i, j));
                gridCanvas.appendChild(cell);
            }
        }
        
        this.updateGrid();
    }
    
    toggleObstacle(row, col) {
        const pos = `${row},${col}`;
        const startPos = `${this.start[0]},${this.start[1]}`;
        const goalPos = `${this.goal[0]},${this.goal[1]}`;
        
        if (pos === startPos || pos === goalPos) return;
        
        if (this.obstacles.has(pos)) {
            this.obstacles.delete(pos);
        } else {
            this.obstacles.add(pos);
        }
        
        this.updateGrid();
    }
    
    updateGrid() {
        const cells = document.querySelectorAll('.grid-cell');
        
        cells.forEach(cell => {
            const row = parseInt(cell.dataset.row);
            const col = parseInt(cell.dataset.col);
            const pos = `${row},${col}`;
            
            cell.className = 'grid-cell';
            cell.textContent = '';
            
            if (row === this.start[0] && col === this.start[1]) {
                cell.classList.add('start');
                cell.textContent = 'S';
            } else if (row === this.goal[0] && col === this.goal[1]) {
                cell.classList.add('goal');
                cell.textContent = 'G';
            } else if (this.obstacles.has(pos)) {
                cell.classList.add('obstacle');
            }
            
            const isInCurrentPath = this.currentPath.some(p => p[0] === row && p[1] === col);
            const isInOptimalPath = this.optimalPath.some(p => p[0] === row && p[1] === col);
            
            if (isInCurrentPath && !cell.classList.contains('start') && !cell.classList.contains('goal')) {
                cell.classList.add('path');
            } else if (isInOptimalPath && !cell.classList.contains('start') && !cell.classList.contains('goal')) {
                cell.classList.add('optimal');
            }
        });
    }
    
    parsePosition(posStr) {
        const parts = posStr.split(',').map(s => parseInt(s.trim()));
        return parts.length === 2 ? parts : null;
    }
    
    showLoading(show = true) {
        const loading = document.getElementById('loading');
        loading.classList.toggle('hidden', !show);
    }
    
    updateResults(message, type = 'info') {
        const results = document.getElementById('results');
        results.innerHTML = `<p class="${type}">${message}</p>`;
    }
    
    async createEnvironment() {
        const startPos = this.parsePosition(document.getElementById('startPos').value);
        const goalPos = this.parsePosition(document.getElementById('goalPos').value);
        
        if (!startPos || !goalPos) {
            this.updateResults('Invalid position format. Use x,y', 'error');
            return;
        }
        
        if (startPos[0] < 0 || startPos[0] >= this.gridSize || 
            startPos[1] < 0 || startPos[1] >= this.gridSize ||
            goalPos[0] < 0 || goalPos[0] >= this.gridSize || 
            goalPos[1] < 0 || goalPos[1] >= this.gridSize) {
            this.updateResults('Positions must be within grid bounds', 'error');
            return;
        }
        
        this.start = startPos;
        this.goal = goalPos;
        
        const obstaclesArray = Array.from(this.obstacles).map(pos => {
            const [row, col] = pos.split(',').map(Number);
            return [row, col];
        });
        
        this.showLoading(true);
        
        try {
            const response = await fetch('/create_environment', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    grid_size: this.gridSize,
                    obstacles: obstaclesArray,
                    start: this.start,
                    goal: this.goal
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.isEnvironmentCreated = true;
                this.updateResults(data.message, 'success');
                this.updateGrid();
                this.checkModelStatus();
            } else {
                this.updateResults(`Error: ${data.message}`, 'error');
            }
        } catch (error) {
            this.updateResults(`Error: ${error.message}`, 'error');
        } finally {
            this.showLoading(false);
        }
    }
    
    async generateData() {
        if (!this.isEnvironmentCreated) {
            this.updateResults('Create environment first', 'error');
            return;
        }
        
        const numTrajectories = parseInt(document.getElementById('numTrajectories').value);
        this.showLoading(true);
        
        try {
            const response = await fetch('/generate_data', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({num_trajectories: numTrajectories})
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.updateResults(data.message, 'success');
            } else {
                this.updateResults(`Error: ${data.message}`, 'error');
            }
        } catch (error) {
            this.updateResults(`Error: ${error.message}`, 'error');
        } finally {
            this.showLoading(false);
        }
    }
    
    async trainModel() {
        if (!this.isEnvironmentCreated) {
            this.updateResults('Generate training data first', 'error');
            return;
        }
        
        const epochs = parseInt(document.getElementById('epochs').value);
        this.showLoading(true);
        this.updateResults('Training and saving model...', 'info');
        
        try {
            const response = await fetch('/train_model', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({epochs: epochs})
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.isModelTrained = true;
                const avgLoss = data.losses.reduce((a, b) => a + b, 0) / data.losses.length;
                this.updateResults(data.message, 'success');
                
                const progress = document.getElementById('trainingProgress');
                progress.innerHTML = `<strong>Training Complete & Saved!</strong><br>Average loss: ${avgLoss.toFixed(4)}`;
                
                this.checkModelStatus();
            } else {
                this.updateResults(`Error: ${data.message}`, 'error');
            }
        } catch (error) {
            this.updateResults(`Error: ${error.message}`, 'error');
        } finally {
            this.showLoading(false);
        }
    }
    
    async generatePath() {
        if (!this.isModelTrained) {
            this.updateResults('Load saved model or train first', 'error');
            return;
        }
        
        const targetReturn = parseInt(document.getElementById('targetReturn').value);
        this.showLoading(true);
        
        try {
            const response = await fetch('/generate_path', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({target_return: targetReturn})
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.currentPath = data.path;
                this.updateGrid();
                
                this.updateResults(
                    `Path generated! Length: ${data.path_length} steps, ` +
                    `Actual return: ${data.actual_return}, Target: ${targetReturn}`, 
                    'success'
                );
            } else {
                this.updateResults(`Error: ${data.message}`, 'error');
            }
        } catch (error) {
            this.updateResults(`Error: ${error.message}`, 'error');
        } finally {
            this.showLoading(false);
        }
    }
    
    async showOptimalPath() {
        if (!this.isEnvironmentCreated) {
            this.updateResults('Create environment first', 'error');
            return;
        }
        
        this.showLoading(true);
        
        try {
            const response = await fetch('/get_optimal_path', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({})
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.optimalPath = data.path;
                this.updateGrid();
                this.updateResults(`Optimal path: ${data.length} steps`, 'success');
            } else {
                this.updateResults(`Error: ${data.message}`, 'error');
            }
        } catch (error) {
            this.updateResults(`Error: ${error.message}`, 'error');
        } finally {
            this.showLoading(false);
        }
    }
}

// Helper function for quick target return buttons
function setTargetReturn(value) {
    document.getElementById('targetReturn').value = value;
}

document.addEventListener('DOMContentLoaded', () => {
    new GridWorldApp();
});