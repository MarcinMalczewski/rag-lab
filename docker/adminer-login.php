<?php

/**
 * Fills the Adminer login form from ADMINER_* environment variables.
 *
 * The form stays on screen. Nothing is submitted.
 * A missing or empty variable leaves that field as Adminer rendered it.
 */
class AdminerEnvLogin extends Adminer\Plugin
{
    /** @var array{driver: string, server: string, username: string, password: string, db: string} */
    private array $login;

    public function __construct()
    {
        $this->login = [
            'driver' => self::env('ADMINER_DRIVER', 'pgsql'),
            'server' => self::env('ADMINER_DEFAULT_SERVER', 'postgres'),
            'username' => self::env('ADMINER_USERNAME'),
            'password' => self::env('ADMINER_PASSWORD'),
            'db' => self::env('ADMINER_DATABASE'),
        ];
    }

    /**
     * Puts one saved login value into its form field.
     *
     * Driver selects PostgreSQL. The other fields get a value attribute.
     */
    public function loginFormField(string $name, string $heading, string $value): string
    {
        $filled = $this->login[$name] ?? '';
        if ($filled === '') {
            return $heading . $value;
        }
        if ($name === 'driver') {
            $value = str_replace(' selected', '', $value);
            $value = str_replace(
                'value="' . $filled . '"',
                'value="' . $filled . '" selected',
                $value,
            );

            return $heading . $value;
        }
        if ($name === 'password' && !str_contains($value, 'value=')) {
            $value = str_replace(
                '<input ',
                '<input value="' . htmlspecialchars($filled, ENT_QUOTES) . '" ',
                $value,
            );

            return $heading . $value;
        }
        $value = preg_replace(
            '/value=([\'"])[^\'"]*\1/',
            'value="' . htmlspecialchars($filled, ENT_QUOTES) . '"',
            $value,
            1,
        ) ?? $value;

        return $heading . $value;
    }

    /** Reads one environment variable, or $default when it is unset or empty. */
    private static function env(string $name, string $default = ''): string
    {
        $value = $_ENV[$name] ?? getenv($name);

        return is_string($value) && $value !== '' ? $value : $default;
    }
}

return new AdminerEnvLogin();
