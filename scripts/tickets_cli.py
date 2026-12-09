"""CLI manual para listar, visualizar e fechar tickets."""

import argparse

from app.config import get_settings
from app.tickets.service import TICKET_STATUSES, Ticket, TicketService


def _print_ticket(ticket: Ticket) -> None:
    print(f"Ticket #{ticket.id}")
    print(f"  sessão: {ticket.session_id}")
    print(f"  customer_ref: {ticket.customer_ref}")
    print(f"  categoria: {ticket.categoria}")
    print(f"  motivo: {ticket.motivo_escalonamento}")
    print(f"  status: {ticket.status}")
    print(f"  criado_em: {ticket.criado_em}")
    print(f"  atualizado_em: {ticket.atualizado_em}")
    print(f"  resumo: {ticket.resumo}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lista e inspeciona tickets de atendimento."
    )
    parser.add_argument(
        "--status",
        choices=TICKET_STATUSES,
        default=None,
        help="Filtra a listagem por status.",
    )
    parser.add_argument(
        "--id",
        type=int,
        default=None,
        help="Mostra um ticket e suas mensagens.",
    )
    parser.add_argument(
        "--close",
        type=int,
        metavar="ID",
        default=None,
        help="Fecha o ticket informado.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    service = TicketService(get_settings())

    if args.close is not None:
        ticket = service.close_ticket(args.close)
        if ticket is None:
            print(f"Ticket #{args.close} não encontrado.")
            return 1
        print(f"Ticket #{ticket.id} fechado.")
        _print_ticket(ticket)
        return 0

    if args.id is not None:
        ticket = service.get_ticket(args.id)
        if ticket is None:
            print(f"Ticket #{args.id} não encontrado.")
            return 1
        _print_ticket(ticket)
        print()
        messages = service.list_messages(ticket.id)
        if not messages:
            print("Sem mensagens.")
            return 0
        print("Mensagens:")
        for message in messages:
            print(
                f"  [{message.criado_em}] {message.role}: {message.texto}"
            )
        return 0

    tickets = service.list_tickets(args.status)
    if not tickets:
        print("Nenhum ticket encontrado.")
        return 0

    for ticket in tickets:
        print(
            f"#{ticket.id} [{ticket.status}] "
            f"sessão={ticket.session_id} categoria={ticket.categoria} "
            f"motivo={ticket.motivo_escalonamento} "
            f"criado_em={ticket.criado_em}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
