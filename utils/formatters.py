"""Jinja template filters."""
from datetime import datetime


def datefmt(value, fmt="%d %b %Y, %I:%M %p"):
    if not isinstance(value, datetime):
        return "-"
    return value.strftime(fmt)


def dateshort(value):
    return datefmt(value, "%d %b %Y")


def pct(value, digits=1):
    """0.873 -> '87.3%'"""
    if value is None:
        return "-"
    return f"{value * 100:.{digits}f}%"


def num(value, digits=1):
    if value is None:
        return "-"
    text = f"{float(value):.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def register(app):
    app.add_template_filter(datefmt, "datefmt")
    app.add_template_filter(dateshort, "dateshort")
    app.add_template_filter(pct, "pct")
    app.add_template_filter(num, "num")
