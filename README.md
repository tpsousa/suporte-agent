# Suporte Agent

Agente de suporte via WhatsApp para provedor de internet.

## Instalar

```bash
cp .env.example .env
uv sync
```

## Rodar

```bash
uv run uvicorn app.main:app --reload
```

## Testar

```bash
uv run pytest
```
