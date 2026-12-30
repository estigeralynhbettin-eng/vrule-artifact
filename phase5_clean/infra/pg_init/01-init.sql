CREATE USER postgres WITH PASSWORD 'skdcnwauicn2ucnaecasdsajdnizucawencascdca';
CREATE DATABASE fineract_tenants OWNER postgres;
CREATE DATABASE fineract_default OWNER postgres;
GRANT ALL PRIVILEGES ON DATABASE fineract_tenants TO postgres;
GRANT ALL PRIVILEGES ON DATABASE fineract_default TO postgres;
\c fineract_tenants
GRANT ALL ON SCHEMA public TO postgres;
\c fineract_default
GRANT ALL ON SCHEMA public TO postgres;
