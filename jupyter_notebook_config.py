from os import environ

c = get_config()  # noqa

c.ExtensionApp.open_browser = False
c.PasswordIdentityProvider.hashed_password = environ["JUPYTER_PASSWORD_HASH"]
