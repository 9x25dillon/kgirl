#!/bin/sh
# run.sh SCENE EXTRA-KWIN-ARGS...
T=/home/kill/fLOTENSUATION/ui/comprehendor/rehearse; S=$1; shift; mkdir -p $T/$S $T/data-$S
cat > $T/$S/in.sh <<X
#!/bin/sh
export QT_ASSUME_STDERR_HAS_CONSOLE=1 QT_LOGGING_RULES='kf*=false;qt.qpa*=false' PYTHONDONTWRITEBYTECODE=1 QT_QPA_PLATFORM=wayland PIPEWIRE_REMOTE=none-here PULSE_SERVER=unix:/none SCENE=$S SECOND_TEST=$T SECOND_DATA_DIR=$T/data-$S SECOND_HASTE=2.5
python3 $T/other2.py & O=\$!; sleep 1
timeout 100 /home/kill/fLOTENSUATION/ui/comprehendor/second/second.py; echo "exit \$?"; kill \$O
X
chmod +x $T/$S/in.sh
env -u DISPLAY KWIN_WAYLAND_NO_PERMISSION_CHECKS=1 timeout 110 dbus-run-session -- kwin_wayland --virtual --width 1920 --height 1080 "$@" --no-lockscreen --socket wl-$S --exit-with-session $T/$S/in.sh > $T/$S/out.txt 2>&1
grep -vE 'dbus-daemon|kwin_|xdg-desktop|atk-bridge|^$|portal' $T/$S/out.txt | head -${LINES_MAX:-60}
