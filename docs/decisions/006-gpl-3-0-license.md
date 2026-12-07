# ADR-006: Adoção da licença GNU GPL-3.0 para distribuição pública

## Status
Accepted

## Date
2026-11-23

## Context
O projeto foi desenvolvido inicialmente em repositório privado e será aberto publicamente. O mantenedor deseja garantir que qualquer pessoa possa usar, estudar e modificar o motor de tradução, mas que versões modificadas redistribuídas também permaneçam open source sob os mesmos termos, impedindo a apropriação fechada do código.

## Decision
Licenciar o projeto sob **GNU General Public License v3.0 (GPL-3.0)** no arquivo `LICENSE` da raiz (commit `79661d7`), referenciado por `pyproject.toml` (`license = { file = "LICENSE" }`).

## Alternatives Considered

### MIT / Apache-2.0
- Prós: adoção comercial sem fricção; compatibilidade ampla.
- Contras: permitem que terceiros fechem o código de derivados e comercializem forks proprietários sem contribuir de volta.
- Rejeitada: não atende ao requisito de copyleft do mantenedor.

### AGPL-3.0
- Prós: exige abertura de código também para uso via SaaS em rede.
- Contras: o `Traduz_Livro` é uma ferramenta 100% CLI local, sem camada de serviço web; GPL-3.0 já cobre adequadamente a distribuição do software.
- Rejeitada por simplicidade (pode ser reavaliada em um novo ADR caso surja distribuição como serviço).

## Consequences
- As dependências principais (`PyMuPDF` sob AGPL-3.0, `Pillow`, `OpenCV`, `pytesseract`, `numpy`) e as fontes embarcadas (`OFL`/`Apache-2.0`) são compatíveis com distribuição sob GPL-3.0.
- A licença vale para o código-fonte do motor `Traduz_Livro` a partir do commit em que foi publicada; livros em PDF de terceiros traduzidos pelo usuário permanecem sujeitos aos direitos autorais de seus respectivos autores/editoras e não devem ser versionados no repositório.
