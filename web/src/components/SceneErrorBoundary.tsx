import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export class SceneErrorBoundary extends Component<Props, State> {
  public state: State = { hasError: false, message: "" };

  public static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error.message || "3D WebGL renderer encountered an unexpected error.",
    };
  }

  public componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Error captured in state for graceful fallback UI
  }

  public render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div className="scene-fallback" role="alert">
          <h2>3D Globe Unavailable</h2>
          <p>{this.state.message}</p>
          <button
            type="button"
            className="btn-subtle"
            onClick={() => this.setState({ hasError: false, message: "" })}
          >
            Retry 3D view
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
