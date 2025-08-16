FROM node:18-alpine

WORKDIR /usr/src/app

COPY package.json /usr/src/app/package.json
COPY public /usr/src/app/public
COPY src /usr/src/app/src
COPY entrypoint.sh /usr/src/app/entrypoint.sh

RUN chmod +x /usr/src/app/entrypoint.sh \
    && npm install --no-audit --no-fund

EXPOSE 3000

ENV REACT_APP_API_URL="http://localhost:8000"

CMD ["/usr/src/app/entrypoint.sh"]


