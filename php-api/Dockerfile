FROM php:8.3-cli-alpine AS verify

WORKDIR /src
COPY . .
RUN php -l index.php && php -l lib.php && php tests/ApiTest.php

FROM php:8.3-cli-alpine

WORKDIR /app
ENV ML_SERVICE_URL=http://ml-backend:5000

COPY --from=verify /src/index.php /src/lib.php ./

RUN addgroup -S appgroup && adduser -S appuser -G appgroup && chown -R appuser:appgroup /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --retries=5 --start-period=5s \
  CMD php -r "exit(@file_get_contents('http://127.0.0.1:8000/health') === false ? 1 : 0);"

CMD ["php", "-S", "0.0.0.0:8000", "/app/index.php"]
