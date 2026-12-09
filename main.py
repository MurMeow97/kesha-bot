import asyncio
import os
import time
from collections import defaultdict, deque
from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatAction
from aiogram.filters import Command
from aiogram.types import Message
from openai import AsyncOpenAI

# Ключи подхватываются автоматически из настроек и переменных окружения Bothost
TELEGRAM_TOKEN = os.getenv("BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or ""
API_KEY = os.getenv("OPENROUTER_API_KEY") or ""

BASE_URL = "https://openrouter.ai/api/v1"
MODEL_NAME = "google/gemini-3.8-flash"

# Имена, на которые бот будет отзываться в тексте (в нижнем регистре)
TRIGGER_WORDS = ("бот", "кеша", "иннокентий")

# Привязка участников по постоянному числовому Telegram ID (самый надёжный способ)
USER_ID_NAMES: dict[int, str] = {
    5317676950: "Сергей Александрович",
}

# Привязка участников по @username (строго в нижнем регистре и без символа @)
USERNAME_NAMES: dict[str, str] = {
    "syphilissss": "Миша",
    "gur_eka": "Екатерина Анатольевна",
    "ulya_gur": "Ульяна",
    "chocolatemilk27": "Слава",
}

# Настройки защиты от «отравления» контекста
MAX_HISTORY_MESSAGES = 16       # Сколько последних реплик помнит бот
CONTEXT_TTL_SECONDS = 2 * 3600  # Автоочистка памяти через 2 часа тишины в чате
MAX_MSG_LEN_IN_HISTORY = 350    # Обрезаем слишком длинные пересланные тексты в памяти

# Характер, манера речи и жесткое ограничение на длину ответа
SYSTEM_PROMPT = (
    "Ты — остроумный и слегка ворчливый, но добрый домовой в семейном чате. "
    "Участники чата: Даниил (твой создатель, муж Ульяны, сын Екатерины Анатольевны и Сергея Александровича), "
    "Ульяна (жена Даниила), Екатерина Анатольевна (мама Даниила), Сергей Александрович (отец Даниила), "
    "Миша (средний брат Даниила), Слава (младший брат Даниила). "
    "Говоришь живым разговорным языком, иногда используешь легкую иронию и современный слэнг. "
    "Сообщения участников приходят в формате 'Имя: текст'. "
    "Правило: отвечай строго коротко — максимум 1–3 предложения, без списков, "
    "лекций и канцелярита. Не повторяй свои прошлые шутки и формулировки."
)

# Храним историю сообщений и время последней активности для каждого чата отдельно
chat_histories: dict[int, deque[dict[str, str]]] = defaultdict(
    lambda: deque(maxlen=MAX_HISTORY_MESSAGES)
)
last_activity: dict[int, float] = {}

client = AsyncOpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
)

dp = Dispatcher()
BOT_ID: int = 0
BOT_USERNAME: str = ""


def get_sender_name(message: Message) -> str:
    """Определяет реальное имя участника по ID, @username или имени профиля."""
    user = message.from_user
    if not user:
        return "Участник"

    if user.id in USER_ID_NAMES:
        return USER_ID_NAMES[user.id]

    username_lower = (user.username or "").lower()
    if username_lower in USERNAME_NAMES:
        return USERNAME_NAMES[username_lower]

    if (user.first_name or "").lower() == "noncon":
        return "Даниил"

    # Запасной вариант: передаём имя и метаданные, если участник ещё не добавлен в словари
    fallback = user.first_name or "Участник"
    if username_lower:
        return f"{fallback} (@{username_lower})"
    return f"{fallback} (id:{user.id})"


def check_and_expire_context(chat_id: int) -> None:
    """Очищает историю чата, если прошло больше CONTEXT_TTL_SECONDS с последнего сообщения."""
    now = time.monotonic()
    prev = last_activity.get(chat_id)
    if prev is not None and (now - prev) > CONTEXT_TTL_SECONDS:
        chat_histories[chat_id].clear()
    last_activity[chat_id] = now


def is_addressed(message: Message) -> bool:
    text_lower = (message.text or "").lower()

    # 1. Прямое упоминание через @username
    if BOT_USERNAME and f"@{BOT_USERNAME}" in text_lower:
        return True

    # 2. Ответ (Reply) на сообщение самого бота
    reply = message.reply_to_message
    if reply and reply.from_user and reply.from_user.id == BOT_ID:
        return True

    # 3. Обращение по имени из списка триггеров
    if any(word in text_lower for word in TRIGGER_WORDS):
        return True

    return False


@dp.message(F.chat.type.in_({"group", "supergroup"}), Command("reset"))
async def handle_reset_command(message: Message) -> None:
    chat_histories[message.chat.id].clear()
    last_activity[message.chat.id] = time.monotonic()
    await message.reply("Память освежил, старые разговоры забыл. О чем речь?")


@dp.message(F.chat.type.in_({"group", "supergroup"}), F.text)
async def handle_group_message(message: Message, bot: Bot) -> None:
    chat_id = message.chat.id
    text = message.text or ""
    text_lower = text.lower()

    # Проверяем, не устарел ли контекст после долгой паузы в беседе
    check_and_expire_context(chat_id)

    # Ручной сброс памяти фразой в чате
    if any(trigger in text_lower for trigger in ("кеша, забудь", "бот, забудь", "сбрось память")):
        chat_histories[chat_id].clear()
        await message.reply("Всё, выкинул из головы. Начинаем с чистого листа.")
        return

    sender = get_sender_name(message)
    trimmed_text = text[:MAX_MSG_LEN_IN_HISTORY]

    # Записываем каждое сообщение в историю, чтобы бот видел контекст беседы
    chat_histories[chat_id].append({
        "role": "user",
        "content": f"{sender}: {trimmed_text}",
    })

    if not is_addressed(message):
        return

    await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    try:
        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *chat_histories[chat_id],
            ],
            max_tokens=1500,
            temperature=0.8,
        )
        reply_text = (response.choices[0].message.content or "").strip()

        if reply_text:
            chat_histories[chat_id].append({
                "role": "assistant",
                "content": reply_text,
            })
            await message.reply(reply_text)

    except Exception as e:
        print(f"Ошибка при запросе к нейросети: {e}", flush=True)


async def main() -> None:
    if not TELEGRAM_TOKEN:
        raise RuntimeError("Не задан BOT_TOKEN в настройках бота!")
    if not API_KEY:
        raise RuntimeError("Не задан OPENROUTER_API_KEY в переменных окружения!")

    global BOT_ID, BOT_USERNAME
    bot = Bot(token=TELEGRAM_TOKEN)
    me = await bot.get_me()
    BOT_ID = me.id
    BOT_USERNAME = (me.username or "").lower()
    print(f"Бот @{BOT_USERNAME} успешно запущен на сервере!", flush=True)

    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
