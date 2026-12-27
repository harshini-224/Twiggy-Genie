
from contextlib import asynccontextmanager
from fastapi import FastAPI

from fastapi.middleware.cors import CORSMiddleware
from app.routes.commerce import router as commerce_router
from app.routes.cart import router as cart_router
from app.routes.orders import router as orders_router
from app.routes.auth import router as auth_router
from app.routes.eval import router as eval_router
from app.routes import agent

from app.mcp_server import mcp, get_mcp_app


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield


app = FastAPI(
    title="Twiggy Commerce API",
    description="Restaurant search, food ordering and MCP server",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cart_router)
app.include_router(orders_router)
app.include_router(commerce_router)
app.include_router(auth_router)
app.include_router(eval_router)
app.include_router(agent.router)

@app.get("/")
def home():
    return {"message": "Welcome to Twiggy Commerce API"}


# Keep this as the final route registration
app.mount("/", get_mcp_app())



