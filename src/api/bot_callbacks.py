"""Telegram bot callback query handler.

This module dispatches inline-button callbacks: timezone selection,
reminder management, and save confirmation.
"""

from __future__ import annotations

import asyncio
import logging

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from telegram import Update
from telegram.constants import ParseMode
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from src.api.bot_graph import aget_graph
from src.api.bot_helpers import truncate_for_telegram
from src.api.bot_keyboards import (
    build_hour_picker_keyboard,
    build_reminders_message,
)
from src.db.user_settings import (
    MAX_REMINDERS,
    add_reminder,
    get_reminders,
    get_user_settings_id,
    remove_reminder,
    update_timezone,
)

logger = logging.getLogger(__name__)


async def handle_callback(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Handle inline button callbacks for save confirmation.

    Args:
        update: The Telegram update containing the callback query.
        context: The Telegram context.
    """
    query = update.callback_query
    if not query or not query.data:
        return

    await query.answer()

    parts = query.data.split("|")
    action = parts[0]

    if action == "tz":
        offset = int(parts[1])
        chat_id = parts[2]
        onboarding = len(parts) > 3 and parts[3] == "1"
        if offset == 0:
            tz_str = "UTC"
        else:
            tz_str = f"Etc/GMT{-offset:+d}"
        await asyncio.to_thread(update_timezone, chat_id, tz_str)
        label = f"UTC{offset:+d}" if offset != 0 else "UTC+0"
        try:
            await query.edit_message_text(text=f"Timezone set to {label} ✅")
        except TelegramError:
            logger.exception("Failed to edit timezone message")

        if onboarding:
            user_settings_id = await asyncio.to_thread(get_user_settings_id, chat_id)
            if user_settings_id:
                reminders = await asyncio.to_thread(get_reminders, user_settings_id)
                text, keyboard = build_reminders_message(
                    reminders, user_settings_id, onboarding=True
                )
                try:
                    await query.message.chat.send_message(text=text, reply_markup=keyboard)  # ty:ignore[unresolved-attribute]
                except TelegramError:
                    logger.exception("Failed to send reminders follow-up")
        return

    if action == "rm_rem":
        if not query.message:
            return
        idx = int(parts[1])
        user_settings_id = parts[2]
        ob = len(parts) > 3 and parts[3] == "1"
        reminders = await asyncio.to_thread(get_reminders, user_settings_id)
        if idx < len(reminders):
            await asyncio.to_thread(remove_reminder, reminders[idx]["id"])
        reminders = await asyncio.to_thread(get_reminders, user_settings_id)
        text, keyboard = build_reminders_message(reminders, user_settings_id, onboarding=ob)
        try:
            await query.edit_message_text(text=text, reply_markup=keyboard)
        except TelegramError:
            logger.exception("Failed to edit reminders message")
        return

    if action == "add_rem":
        if not query.message:
            return
        user_settings_id = parts[1]
        ob = len(parts) > 2 and parts[2] == "1"
        keyboard = build_hour_picker_keyboard(user_settings_id, onboarding=ob)
        try:
            await query.edit_message_text(
                text="🕐 Select a time for the new reminder:",
                reply_markup=keyboard,
            )
        except TelegramError:
            logger.exception("Failed to edit hour picker message")
        return

    if action == "add_hr":
        if not query.message:
            return
        hour = int(parts[1])
        user_settings_id = parts[2]
        ob = len(parts) > 3 and parts[3] == "1"
        time_str = f"{hour:02d}:00"
        result = await asyncio.to_thread(add_reminder, user_settings_id, time_str)

        # Handle discriminated result
        from src.db.user_settings import AddReminderResult

        if result == AddReminderResult.LIMIT_REACHED:
            try:
                await query.edit_message_text(text=f"⚠️ Maximum {MAX_REMINDERS} reminders reached.")
            except TelegramError:
                logger.exception("Failed to edit max reminders message")
            return

        if result == AddReminderResult.DB_ERROR:
            try:
                await query.edit_message_text(text="❌ Couldn't add reminder.")
            except TelegramError:
                logger.exception("Failed to edit DB error message")
            return

        reminders = await asyncio.to_thread(get_reminders, user_settings_id)
        text, keyboard = build_reminders_message(reminders, user_settings_id, onboarding=ob)
        try:
            await query.edit_message_text(text=text, reply_markup=keyboard)
        except TelegramError:
            logger.exception("Failed to edit reminders message")
        return

    if action == "rem_done":
        user_settings_id = parts[1]
        ob = len(parts) > 2 and parts[2] == "1"
        reminders = await asyncio.to_thread(get_reminders, user_settings_id)
        if reminders:
            lines = ["⏰ Reminders set ✅", ""]
            for r in reminders:
                lines.append(f"  • {r['time'][:5]}")
            text = "\n".join(lines)
        else:
            text = "⏰ No reminders set."
        try:
            await query.edit_message_text(text=text)
        except TelegramError:
            logger.exception("Failed to edit rem_done message")

        if ob and query.message:
            try:
                await query.message.chat.send_message(
                    text="You're all set.\nShare your first thought 👇"
                )
            except TelegramError:
                logger.exception("Failed to send onboarding final message")
        return

    # Save confirmation: callback_data = "save_yes|<thread_id>|<chat_id>"
    # or "save_no|<thread_id>|<chat_id>"
    if action not in ("save_yes", "save_no"):
        return

    if not query.message:
        return

    thread_id = parts[1] if len(parts) > 1 else ""
    callback_chat_id = parts[2] if len(parts) > 2 else ""
    approved = action == "save_yes"

    expected_thread_id = str(query.message.chat.id)
    if callback_chat_id != str(query.message.chat.id) or thread_id != expected_thread_id:
        try:
            await query.edit_message_text(text="Please run /start first.")
        except TelegramError:
            logger.exception("Failed to edit message")
        return

    user_settings_id = await asyncio.to_thread(get_user_settings_id, callback_chat_id)
    if not user_settings_id:
        try:
            await query.edit_message_text(text="Please run /start first.")
        except TelegramError:
            logger.exception("Failed to edit message")
        return

    graph = await aget_graph(context)
    config = RunnableConfig(
        {"configurable": {"thread_id": thread_id, "user_settings_id": user_settings_id}}
    )

    try:
        result = await graph.ainvoke(
            Command(resume={"approved": approved}),
            config=config,
        )

        messages = result.get("messages", [])
        response = messages[-1].content if messages and hasattr(messages[-1], "content") else ""
        response = response or ("Memory saved! ✅" if approved else "Save cancelled. ❌")

    except Exception:
        logger.exception("Error processing callback")
        response = "Sorry, something went wrong."

    try:
        await query.edit_message_text(
            text=truncate_for_telegram(response),
            parse_mode=ParseMode.HTML,
        )
    except TelegramError:
        logger.exception("Failed to edit callback message")
