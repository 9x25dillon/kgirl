from .config import DialParams


PRESETS: tuple[DialParams, ...] = (
    DialParams(.05, .02, 5.0, "strict", .80, 20, 8, "high", 5),
    DialParams(.08, .04, 4.0, "strict", .72, 18, 12, "high", 4),
    DialParams(.12, .06, 3.0, "standard", .64, 16, 16, "high", 3),
    DialParams(.18, .08, 3.0, "standard", .56, 14, 24, "med", 3),
    DialParams(.22, .10, 2.0, "standard", .48, 12, 32, "med", 2),
    DialParams(.28, .12, 2.0, "standard", .40, 10, 40, "med", 2),
    DialParams(.35, .16, 2.0, "standard", .32, 8, 48, "med", 2),
    DialParams(.42, .20, 1.0, "relaxed-sandbox", .24, 7, 56, "low", 1),
    DialParams(.50, .24, 1.0, "relaxed-sandbox", .16, 6, 64, "low", 1),
    DialParams(.60, .30, 1.0, "relaxed-sandbox", .08, 5, 72, "low", 1),
    DialParams(.70, .35, 1.0, "relaxed-sandbox", .00, 4, 80, "low", 1),
)
