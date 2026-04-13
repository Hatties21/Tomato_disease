@echo off
REM Generate self-signed SSL certificates for development (Windows)
REM For production, use certificates from a trusted CA

set CERT_DIR=%~dp0..\certs
if not exist "%CERT_DIR%" mkdir "%CERT_DIR%"

echo Generating self-signed SSL certificate for development...

REM Generate private key and certificate
openssl req -x509 -newkey rsa:4096 ^
  -keyout "%CERT_DIR%\server.key" ^
  -out "%CERT_DIR%\server.crt" ^
  -days 365 ^
  -nodes ^
  -subj "/C=US/ST=State/L=City/O=CardiacRisk/CN=localhost"

if %ERRORLEVEL% EQU 0 (
  echo SSL certificate generated successfully
  echo    Certificate: %CERT_DIR%\server.crt
  echo    Key: %CERT_DIR%\server.key
  echo.
  echo WARNING: Self-signed certificates should only be used for development!
  echo    For production, obtain certificates from a trusted Certificate Authority.
) else (
  echo Failed to generate certificate
  echo    Make sure OpenSSL is installed and in your PATH
  exit /b 1
)
