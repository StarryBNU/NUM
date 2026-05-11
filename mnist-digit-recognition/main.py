"""
MNIST 数字识别项目主入口
提供简单的命令行界面来训练、评估和预测
"""

import sys
import argparse


def main():
    parser = argparse.ArgumentParser(
        description="MNIST 数字识别深度学习项目",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  训练模型:        python main.py train --model cnn
  继续训练:        python main.py train --model cnn --resume
  评估模型:        python main.py evaluate --model cnn
  分析错误:        python main.py evaluate --model cnn --analyze
  随机预测:        python main.py predict --model cnn --interactive
  单张图片预测:     python main.py predict --model cnn --image path/to/image.png
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--model', type=str, default='cnn', choices=['simple', 'cnn'],
                              help='模型类型 (default: cnn)')
    train_parser.add_argument('--resume', action='store_true',
                              help='从上次保存的模型继续训练')
    
    # 评估命令
    eval_parser = subparsers.add_parser('evaluate', help='评估模型')
    eval_parser.add_argument('--model', type=str, default='cnn', choices=['simple', 'cnn'],
                             help='模型类型 (default: cnn)')
    eval_parser.add_argument('--weights', type=str, default=None,
                             help='模型权重文件路径')
    eval_parser.add_argument('--analyze', action='store_true',
                             help='分析错误预测样本')
    
    # 预测命令
    predict_parser = subparsers.add_parser('predict', help='预测')
    predict_parser.add_argument('--model', type=str, default='cnn', choices=['simple', 'cnn'],
                                help='模型类型 (default: cnn)')
    predict_parser.add_argument('--weights', type=str, default=None,
                                help='模型权重文件路径')
    predict_parser.add_argument('--image', type=str, default=None,
                                help='单张图片路径')
    predict_parser.add_argument('--interactive', action='store_true',
                                help='交互式预测（随机选取测试样本）')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    if args.command == 'train':
        from src.train import train
        train(model_type=args.model, resume=args.resume)
    
    elif args.command == 'evaluate':
        from src.evaluate import evaluate, analyze_errors
        evaluate(model_path=args.weights, model_type=args.model)
        if args.analyze:
            analyze_errors(model_path=args.weights, model_type=args.model)
    
    elif args.command == 'predict':
        from src.predict import interactive_predict, predict, load_model, visualize_prediction
        
        if args.image:
            model = load_model(args.weights, args.model)
            result = predict(model, args.image)
            print(f"\n预测结果: {result['prediction']}")
            print(f"置信度: {result['confidence']:.2%}")
            visualize_prediction(result, save_path="single_prediction.png")
        else:
            interactive_predict(args.weights, args.model)


if __name__ == "__main__":
    main()
