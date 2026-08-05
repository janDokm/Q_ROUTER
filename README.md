# Q-Router

**A Deep Q-Network agent that learns to navigate real city road networks.**

Q-Router trains a reinforcement learning agent on the actual street graph of Kuala Lumpur — pulled live from OpenStreetMap, 20,714 intersections and 44,061 road segments — and serves it through a FastAPI backend. A React + TypeScript frontend renders the AI-generated route on Google Maps side-by-side with Google's own reference route, so you can see how the agent's path compares in real time.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DQN-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Overview

Most route-optimization demos run on toy grids or synthetic graphs. Q-Router trains directly on a real city's road network, treating each intersection as a state and each outgoing road as an action.

The agent — a Double DQN with experience replay, action masking, and reward shaping — learns to reach a destination while minimizing travel time, without ever being told the shortest path. At inference time, if the learned policy fails to reach the destination, the backend automatically falls back to Dijkstra's algorithm, so the system always returns a usable route.

## How it works

```mermaid
flowchart LR
    A["React frontend<br/>(Google Maps + Places)"] -->|"POST /api/dqn-route"| B["FastAPI backend"]
    B --> C{"DQN reaches<br/>destination?"}
    C -->|yes| D["Double DQN policy<br/>(PyTorch)"]
    C -->|no| E["Dijkstra fallback<br/>(NetworkX)"]
    D --> F["Road graph<br/>(OSMnx / OpenStreetMap)"]
    E --> F
    F -->|"route coordinates"| A
```

### State representation
Each state is a 9-dimensional vector encoding the agent's current position, the destination, and their relative geometry (`graph_env.py::encode_state`):
- normalized lat/lng of the current node and the destination
- delta lat, delta lng
- Euclidean distance to the destination
- bearing toward the destination (sin, cos)

### Action space
Actions are the up to 8 outgoing roads from the current intersection. Since intersections have variable degree, an action mask disables the actions that don't correspond to a real road.

### Reward shaping
- `+1000 − travel_time` for reaching the destination
- `−travel_time` per step, so faster roads are preferred
- distance-based shaping that rewards moving closer to the goal
- `−50` for revisiting a node, `−100` for an invalid action

### Learning algorithm
Double DQN, to reduce the overestimation bias of vanilla DQN:
- separate policy and target networks, target synced every 100 updates
- experience replay buffer (100k transitions)
- epsilon-greedy exploration, decaying 1.0 → 0.05
- Huber loss with gradient clipping

## Features
- Trains on a real, drivable road network with actual OSM-derived travel times
- Double DQN agent with action masking for variable-degree intersections
- Automatic Dijkstra fallback if the learned policy doesn't converge on a route
- Interactive frontend with Google Places autocomplete and live route comparison
- Typed FastAPI backend with health and graph-info endpoints

## Tech stack
| Layer | Tools |
|---|---|
| Reinforcement learning | PyTorch, Double DQN, experience replay |
| Graph & routing | OSMnx, NetworkX, Dijkstra fallback |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | React 18, TypeScript, Vite, Google Maps JavaScript API |

## Project structure
```
q-router/
├── backend/
│   ├── main.py             # FastAPI server, /api/dqn-route endpoint
│   ├── dqn_agent.py        # Double DQN network, replay buffer, agent
│   ├── graph_env.py        # OSMnx graph environment: state, reward, action logic
│   ├── train.py             # Training loop
│   ├── dqn_model.pth        # Trained model weights
│   └── requirements.txt
├── src/
│   ├── components/RoutingOptimization.tsx  # Map + controls UI
│   ├── App.tsx
│   └── main.tsx
├── index.html
└── package.json
```

## Getting started

### Prerequisites
- Python 3.11+
- Node.js 18+
- A Google Maps JavaScript API key with Places and Directions enabled

### 1. Backend
```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
On first run, the server downloads and caches the Kuala Lumpur road graph from OpenStreetMap — this can take a few minutes.

### 2. (Optional) train the model yourself
```bash
python train.py --place "Kuala Lumpur, Malaysia" --episodes 5000
```

### 3. Frontend
```bash
cp .env.example .env   # add your VITE_GOOGLE_MAPS_API_KEY
npm install
npm run dev
```

## API

**`POST /api/dqn-route`**
```json
{
  "origin": { "lat": 3.1390, "lng": 101.6869 },
  "destination": { "lat": 3.1478, "lng": 101.6953 },
  "use_dqn": true
}
```
Returns the route as a list of `{lat, lng}` points, along with which method produced it: `dqn`, `dijkstra_fallback`, or `dijkstra`.

**`GET /api/health`** / **`GET /api/graph-info`** — server and graph status.

## Future improvements
- Graph neural network state encoder instead of hand-crafted geometric features
- Multi-city support with a configurable place name
- Traffic-aware travel times instead of static OSM speed estimates

## License
MIT — see [LICENSE](LICENSE).
# Q_ROUTER
