import json
from collections import deque

from fastapi import WebSocket


class EventManager:
    def __init__(self):
        self.connections: list[WebSocket] = []
        self.events = deque(maxlen=200)

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.connections:
            self.connections.remove(websocket)

    async def publish(self, event):
        if hasattr(event, "model_dump"):
            data = event.model_dump(mode="json")
        else:
            data = event

        self.events.append(data)

        disconnected = []

        for connection in list(self.connections):
            try:
                await connection.send_text(json.dumps(data))
            except Exception:
                disconnected.append(connection)

        for connection in disconnected:
            self.disconnect(connection)

    def get_recent_events(self):
        return list(self.events)


event_manager = EventManager()
