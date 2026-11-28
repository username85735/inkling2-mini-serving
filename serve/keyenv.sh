# source me: sets INKLING_API_KEY from a local random key file (created on first use).
K="${INKLING_KEY_FILE:-$HOME/.inkling_key}"
[ -f "$K" ] || python3 -c "import secrets,sys;open(sys.argv[1],'w').write(secrets.token_hex(24))" "$K"
export INKLING_API_KEY="$(cat "$K")" OPENAI_API_KEY="$(cat "$K")"
