import type { Tool, ToolRegistry } from "./types.js";

export class InMemoryToolRegistry implements ToolRegistry {
  private readonly tools = new Map<string, Tool>();

  /**
   * Registering the same name twice is rejected rather than silently replacing
   * the earlier tool. A shadowed tool is close to impossible to spot from the
   * outside: the agent keeps working, just with different behaviour.
   */
  register(tool: Tool): void {
    if (this.tools.has(tool.name)) {
      throw new Error(`Tool '${tool.name}' is already registered`);
    }
    this.tools.set(tool.name, tool);
  }

  get(name: string): Tool | undefined {
    return this.tools.get(name);
  }

  names(): string[] {
    return [...this.tools.keys()].sort();
  }
}
