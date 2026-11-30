"""Задать новый пароль для аккаунта PeakCut прямо на этом компьютере.
Запуск:  python reset_password.py ваш@email.com
Пароль вводится два раза и на экране не виден. Все входы в аккаунт сбрасываются."""
import getpass, sys
import sqlalchemy as sa
from studio import db, auth

db.init()
if len(sys.argv) != 2:
    sys.exit("Укажите email:  python reset_password.py ваш@email.com")
email = sys.argv[1].strip().lower()
with db.engine.connect() as c:
    u = c.execute(sa.select(db.users).where(db.users.c.email == email)).first()
if not u:
    with db.engine.connect() as c:
        emails = [r.email for r in c.execute(sa.select(db.users.c.email))]
    sys.exit(f"Аккаунта {email} нет. Есть такие: {', '.join(emails) or 'ни одного'}")
p1 = getpass.getpass("Новый пароль (не меньше 8 символов): ")
p2 = getpass.getpass("Ещё раз: ")
if p1 != p2:
    sys.exit("Пароли не совпали, ничего не изменено.")
if not 8 <= len(p1) <= 200:
    sys.exit("Пароль должен быть от 8 до 200 символов, ничего не изменено.")
with db.engine.begin() as c:
    c.execute(db.users.update().where(db.users.c.id == u.id).values(password_hash=auth.hash_password(p1)))
    c.execute(db.sessions.delete().where(db.sessions.c.user_id == u.id))
print(f"Готово: пароль для {email} изменён. Войдите с новым паролем.")
