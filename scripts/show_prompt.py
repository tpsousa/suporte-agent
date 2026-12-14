"""Mostra os prompts enviados ao LLM em uma conversa fictícia.

Uso manual para inspecionar o histórico montado por ``generate_reply``. O LLM
falso apenas imprime as mensagens de sistema e de usuário recebidas em cada
chamada e devolve uma decisão pré-definida para a conversa continuar.
"""

import asyncio
import json

from app.agent.intent import Intent
from app.agent.responder import generate_reply
from app.memory.session import Session, Turn

CONVERSATION = (
    "minha internet está lenta",
    "wifi",
    "já reiniciei",
)

DECISIONS = (
    {
        "action": "ask_diagnostic",
        "reply": "Você está usando Wi-Fi ou cabo?",
        "summary": "Cliente relata lentidão.",
    },
    {
        "action": "ask_diagnostic",
        "reply": "As luzes do roteador estão normais?",
        "summary": "Cliente usa Wi-Fi e ainda relata lentidão.",
    },
    {
        "action": "give_steps",
        "reply": "Reinicie o roteador e me diga se a lentidão continua.",
        "summary": "Cliente já reiniciou o roteador.",
    },
)


class PrintingLLM:
    """Imprime os prompts recebidos e devolve decisões roteirizadas."""

    def __init__(self, decisions: tuple[dict[str, str], ...]) -> None:
        self._decisions = [json.dumps(item) for item in decisions]

    async def complete_json(self, system: str, user: str) -> str:
        print("=" * 72)
        print("SYSTEM:")
        print(system)
        print("-" * 72)
        print("USER:")
        print(user)
        print("=" * 72)
        print()
        return self._decisions.pop(0)


async def run() -> None:
    """Simula três turnos registrando o histórico como o orquestrador faz."""
    session = Session(
        session_id="show-prompt",
        intent=Intent.INTERNET_LENTA,
    )
    llm = PrintingLLM(DECISIONS)

    for message in CONVERSATION:
        session.history.append(Turn(role="cliente", texto=message))
        session.turns += 1
        decision = await generate_reply(session, message, [], llm)
        session.history.append(Turn(role="agente", texto=decision.reply))

    print("Fim da conversa fictícia.")


def main() -> int:
    asyncio.run(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
