"""
FastAPI server — DQN route optimization backend.

Start with:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import os
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

from dqn_agent import DQNAgent
from graph_env import MAX_ACTIONS, GraphEnvironment

PLACE_NAME = os.getenv("PLACE_NAME", "Kuala Lumpur, Malaysia")
MODEL_PATH = os.getenv("MODEL_PATH", "dqn_model.pth")

env: Optional[GraphEnvironment] = None
agent: Optional[DQNAgent] = None

#Runs once when the server boots up, before it accepts any requests.
@asynccontextmanager
async def lifespan(app: FastAPI):
    global env, agent
    print(f"[startup] Loading OSM graph for '{PLACE_NAME}'…")
    env = GraphEnvironment(PLACE_NAME)

    agent = DQNAgent(state_dim=env.STATE_DIM, action_dim=MAX_ACTIONS)
    loaded = agent.load(MODEL_PATH)
    if not loaded:
        print("[startup] No trained model found — inference will use untrained weights.")
        print(f"[startup] Run: python train.py --place \"{PLACE_NAME}\" to train first.")
    yield
    # shutdown: nothing to clean up


app = FastAPI(title="Q-Router API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Schemas
# ------------------------------------------------------------------


class RouteRequest(BaseModel):
    origin: Dict[str, float]       # {"lat": ..., "lng": ...}
    destination: Dict[str, float]  # {"lat": ..., "lng": ...}
    use_dqn: bool = True


class RouteResponse(BaseModel):
    path: List[Dict[str, float]]   # [{"lat": ..., "lng": ...}, ...]
    method: str
    node_count: int
    fallback: bool = False


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------


@app.post("/api/dqn-route", response_model=RouteResponse)
async def dqn_route(req: RouteRequest) -> RouteResponse:
    if env is None or agent is None:
        raise HTTPException(503, "Server is still initializing — retry in a moment.")

    try:
        origin_node = env.get_nearest_node(req.origin["lat"], req.origin["lng"])
        dest_node = env.get_nearest_node(req.destination["lat"], req.destination["lng"])
    except Exception as exc:
        raise HTTPException(400, f"Could not map coordinates to graph nodes: {exc}")

    if origin_node == dest_node:
        coords = env.path_to_coords([origin_node])
        return RouteResponse(path=coords, method="same_node", node_count=1)

    method = "dqn"
    fallback = False

    if req.use_dqn:
        path = agent.greedy_path(env, origin_node, dest_node, max_steps=300)
        if not path or path[-1] != dest_node:
            # DQN didn't reach destination — fall back to Dijkstra
            fallback = True
            method = "dijkstra_fallback"
            path = env.dijkstra_path(origin_node, dest_node)
    else:
        method = "dijkstra"
        path = env.dijkstra_path(origin_node, dest_node)

    if not path:
        raise HTTPException(404, "No path exists between origin and destination.")

    return RouteResponse(
        path=env.path_to_coords(path),
        method=method,
        node_count=len(path),
        fallback=fallback,
    )


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "graph_loaded": env is not None,
        "model_trained": os.path.exists(MODEL_PATH),
        "place": PLACE_NAME,
        "nodes": env.node_count if env else 0,
        "edges": env.G.number_of_edges() if env else 0,
    }


@app.get("/api/graph-info")
async def graph_info() -> dict:
    if env is None:
        raise HTTPException(503, "Graph not loaded.")
    return {
        "place": env.place_name,
        "nodes": env.node_count,
        "edges": env.G.number_of_edges(),
    }
