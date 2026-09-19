"""负责直接操作 MySQL：

创建 Prompt；
创建草稿版本；
查询所有版本；
查询已发布版本；
发布新版本；
自动把旧发布版本改为 archived；
使用事务避免同时出现两个发布版本。"""

from __future__ import annotations

from typing import Any

from .database import Database


class PromptRepository:
    """负责 Prompt 模板和版本的 MySQL 读写。"""

    def __init__(self, database: Database):
        self.database = database

    def create_template(
        self,
        name: str,
        description: str | None = None,
    ) -> dict[str, Any]:
        template_id = self.database.insert(
            """
            INSERT INTO prompt_templates(name, description)
            VALUES (%s, %s)
            """,
            (name, description),
        )
        return self.get_template_by_id(template_id)

    def get_template_by_id(
        self,
        template_id: int,
    ) -> dict[str, Any] | None:
        return self.database.fetch_one(
            """
            SELECT id, name, description, created_at, updated_at
            FROM prompt_templates
            WHERE id = %s
            """,
            (template_id,),
        )

    def get_template_by_name(
        self,
        name: str,
    ) -> dict[str, Any] | None:
        return self.database.fetch_one(
            """
            SELECT id, name, description, created_at, updated_at
            FROM prompt_templates
            WHERE name = %s
            """,
            (name,),
        )

    def list_templates(self) -> list[dict[str, Any]]:
        return self.database.fetch_all(
            """
            SELECT
                template.id,
                template.name,
                template.description,
                template.created_at,
                template.updated_at,
                version.version AS published_version
            FROM prompt_templates AS template
            LEFT JOIN prompt_versions AS version
              ON version.prompt_id = template.id
             AND version.status = 'published'
            ORDER BY template.id DESC
            """
        )

    def create_version(
        self,
        prompt_id: int,
        version: str,
        content: str,
        checksum: str,
    ) -> dict[str, Any]:
        version_id = self.database.insert(
            """
            INSERT INTO prompt_versions(
                prompt_id,
                version,
                content,
                status,
                checksum
            )
            VALUES (%s, %s, %s, 'draft', %s)
            """,
            (prompt_id, version, content, checksum),
        )
        return self.get_version_by_id(version_id)

    def get_version_by_id(
        self,
        version_id: int,
    ) -> dict[str, Any] | None:
        return self.database.fetch_one(
            """
            SELECT
                version.id,
                version.prompt_id,
                template.name,
                version.version,
                version.content,
                version.status,
                version.checksum,
                version.created_at,
                version.published_at
            FROM prompt_versions AS version
            JOIN prompt_templates AS template
              ON template.id = version.prompt_id
            WHERE version.id = %s
            """,
            (version_id,),
        )

    def get_version(
        self,
        name: str,
        version: str,
    ) -> dict[str, Any] | None:
        return self.database.fetch_one(
            """
            SELECT
                prompt_version.id,
                prompt_version.prompt_id,
                template.name,
                prompt_version.version,
                prompt_version.content,
                prompt_version.status,
                prompt_version.checksum,
                prompt_version.created_at,
                prompt_version.published_at
            FROM prompt_versions AS prompt_version
            JOIN prompt_templates AS template
              ON template.id = prompt_version.prompt_id
            WHERE template.name = %s
              AND prompt_version.version = %s
            """,
            (name, version),
        )

    def get_published(
        self,
        name: str,
    ) -> dict[str, Any] | None:
        return self.database.fetch_one(
            """
            SELECT
                version.id,
                version.prompt_id,
                template.name,
                version.version,
                version.content,
                version.status,
                version.checksum,
                version.created_at,
                version.published_at
            FROM prompt_versions AS version
            JOIN prompt_templates AS template
              ON template.id = version.prompt_id
            WHERE template.name = %s
              AND version.status = 'published'
            LIMIT 1
            """,
            (name,),
        )

    def list_versions(
        self,
        name: str,
    ) -> list[dict[str, Any]]:
        return self.database.fetch_all(
            """
            SELECT
                version.id,
                version.prompt_id,
                template.name,
                version.version,
                version.content,
                version.status,
                version.checksum,
                version.created_at,
                version.published_at
            FROM prompt_versions AS version
            JOIN prompt_templates AS template
              ON template.id = version.prompt_id
            WHERE template.name = %s
            ORDER BY version.id DESC
            """,
            (name,),
        )

    def publish(
        self,
        name: str,
        version: str,
    ) -> dict[str, Any] | None:
        """在一个事务中归档旧版本并发布目标版本。"""

        with (
            self.database.transaction() as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(
                """
                SELECT prompt_version.id, prompt_version.prompt_id
                FROM prompt_versions AS prompt_version
                JOIN prompt_templates AS template
                  ON template.id = prompt_version.prompt_id
                WHERE template.name = %s
                  AND prompt_version.version = %s
                FOR UPDATE
                """,
                (name, version),
            )
            target = cursor.fetchone()

            if target is None:
                return None

            cursor.execute(
                """
                UPDATE prompt_versions
                SET status = 'archived'
                WHERE prompt_id = %s
                  AND status = 'published'
                """,
                (target["prompt_id"],),
            )
            cursor.execute(
                """
                UPDATE prompt_versions
                SET status = 'published',
                    published_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (target["id"],),
            )

        return self.get_version(name, version)