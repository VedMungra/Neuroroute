# Debian, not Alpine: TypeScript 7 ships a native compiler per platform, and its Linux build
# does not resolve on Alpine (musl). Only this build stage needs Node; Caddy serves the output.
FROM node:22-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM caddy:2-alpine
COPY Caddyfile /etc/caddy/Caddyfile
COPY --from=build /app/dist /srv
