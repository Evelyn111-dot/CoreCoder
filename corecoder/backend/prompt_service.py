"""负责业务逻辑：

检查 Prompt 名称和内容；
计算内容 SHA-256；
判断模板、版本是否存在；
发布指定版本；
使用 $变量名 渲染 Prompt"""

from __future__ import annotations

import hashlib
from string import Template
from typing import Any

from .prompt_repository import PromptRepository


class PromptService:
    """提供 Prompt 创建、版本发布和渲染业务。"""

    def __init__(self, repository: PromptRepository):
        self.repository = repository

    def create_template(
        self,
        name: str,
        description: str | None = None,
    ) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ValueError("Prompt 名称不能为空")
        return self.repository.create_template(name, description)

    def list_templates(self) -> list[dict[str, Any]]:
        return self.repository.list_templates()

    def create_version(
        self,
        name: str,
        version: str,
        content: str,
    ) -> dict[str, Any]:
        template = self.repository.get_template_by_name(name)
        if template is None:
            raise LookupError(f"Prompt 不存在: {name}")

        version = version.strip()
        content = content.strip()
        if not version:
            raise ValueError("Prompt 版本不能为空")
        if not content:
            raise ValueError("Prompt 内容不能为空")

        checksum = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return self.repository.create_version(
            prompt_id=template["id"],
            version=version,
            content=content,
            checksum=checksum,
        )

    def list_versions(self, name: str) -> list[dict[str, Any]]:
        if self.repository.get_template_by_name(name) is None:
            raise LookupError(f"Prompt 不存在: {name}")
        return self.repository.list_versions(name)

    def publish(
        self,
        name: str,
        version: str,
    ) -> dict[str, Any]:
        published = self.repository.publish(name, version)
        if published is None:
            raise LookupError(f"Prompt 版本不存在: {name}@{version}")
        return published

    def get_published(self, name: str) -> dict[str, Any] | None:
        return self.repository.get_published(name)

    def render_published(
        self,
        name: str,
        **values: str,
    ) -> str | None:
        published = self.repository.get_published(name)
        if published is None:
            return None

        try:
            return Template(published["content"]).substitute(**values)
        except KeyError as error:
            missing = error.args[0]
            raise ValueError(f"Prompt 缺少模板变量: {missing}") from error