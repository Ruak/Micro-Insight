import { Workspace } from "../components/Workspace";
import type { KnowledgePayload } from "../types";

interface WorkspacePageProps {
  knowledge: KnowledgePayload | null;
}

export function WorkspacePage({ knowledge }: WorkspacePageProps) {
  return <Workspace knowledge={knowledge} />;
}
