"""Flask extensions live here so that models and the app can both import them without circular imports."""
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()
