# 필요한 라이브러리 임포트
import os  # 파일 시스템 경로 조작을 위한 모듈
from config import cfg  # 설정 파일을 관리하는 config 모듈 (yacs 라이브러리 사용)
import argparse  # 명령줄 인자 파싱을 위한 모듈
from datasets import make_dataloader  # 데이터셋을 로드하고 DataLoader를 생성하는 함수
from model import make_model  # 모델을 생성하는 함수
from processor import do_inference  # 추론(inference)을 수행하는 함수
from utils.logger import setup_logger  # 로깅을 설정하는 함수
import torch  # type: ignore  # PyTorch 메인 모듈


if __name__ == "__main__":
    # 명령줄 인자 파서 생성
    # ReID(Re-identification) 모델의 테스트/추론을 위한 스크립트
    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    
    # 설정 파일 경로를 받는 인자 추가
    # 예: --config_file configs/Market/vit_transreid_stride.yml
    parser.add_argument(
        "--config_file", default="", help="path to config file", type=str
    )
    
    # 명령줄에서 직접 설정을 수정할 수 있는 인자 추가
    # 예: MODEL.DEVICE_ID "('0')" TEST.WEIGHT "('model/vit_transreid_market.pth')"
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    # 명령줄 인자 파싱
    args = parser.parse_args()


    # 설정 파일이 제공된 경우, 해당 파일에서 설정을 로드
    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    
    # 명령줄에서 추가로 제공된 설정 옵션들을 병합
    # 예: MODEL.DEVICE_ID "('0')" 형태로 전달된 옵션들을 적용
    cfg.merge_from_list(args.opts)
    
    # 설정을 고정 (이후 변경 불가)
    cfg.freeze()

    # 출력 디렉토리 설정 (로그 파일과 결과를 저장할 위치)
    output_dir = cfg.OUTPUT_DIR
    
    # 출력 디렉토리가 존재하지 않으면 생성
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 로거 설정 (테스트 모드로 설정)
    logger = setup_logger("transreid", output_dir, if_train=False)
    
    # 명령줄 인자 정보를 로그에 기록
    logger.info(args)

    # 설정 파일이 제공된 경우, 설정 파일의 전체 내용을 로그에 기록
    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    
    # 사용할 디바이스 선택 (CUDA 우선, 없다면 CPU)
    use_cuda = torch.cuda.is_available()
    if use_cuda and cfg.MODEL.DEVICE_ID:
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID
        logger.info("CUDA 환경에서 실행합니다. DEVICE_ID: {}".format(cfg.MODEL.DEVICE_ID))
    else:
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        if cfg.is_frozen():
            cfg.defrost()
        cfg.MODEL.DEVICE = 'cpu'
        cfg.MODEL.DEVICE_ID = ''
        cfg.freeze()
        logger.info("CUDA를 사용할 수 없어 CPU 모드로 실행합니다.")

    # 최종 설정 정보를 로그에 기록 (디바이스 설정 후 출력)
    logger.info("Running with config:\n{}".format(cfg))

    # 데이터 로더 생성
    # train_loader: 학습용 데이터 로더
    # train_loader_normal: 정규화된 학습용 데이터 로더 (데이터 증강 없음)
    # val_loader: 검증/테스트용 데이터 로더
    # num_query: 쿼리 이미지의 개수 (ReID 평가에서 사용)
    # num_classes: 데이터셋의 사람/객체 ID 개수
    # camera_num: 카메라 개수 (SIE 모듈에서 사용)
    # view_num: 뷰포인트 개수 (SIE 모듈에서 사용)
    train_loader, train_loader_normal, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)

    # 모델 생성
    # 설정에 따라 Transformer 기반 또는 ResNet 기반 모델을 생성
    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num = view_num)
    
    # 학습된 모델 가중치 로드
    # cfg.TEST.WEIGHT에 지정된 경로의 체크포인트 파일을 로드
    model.load_param(cfg.TEST.WEIGHT)

    # VehicleID 데이터셋의 경우 특별 처리
    # VehicleID는 랜덤 샘플링을 사용하므로 10번 반복 평가하여 평균을 계산
    if cfg.DATASETS.NAMES == 'VehicleID':
        # 10번의 trial로 반복 평가
        for trial in range(10):
            # 각 trial마다 데이터 로더를 다시 생성 (랜덤 샘플링)
            train_loader, train_loader_normal, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)
            
            # 추론 수행 및 평가 결과 반환
            # rank_1: Rank-1 정확도 (가장 높은 순위에서 정확히 맞춘 비율)
            # rank5: Rank-5 정확도 (상위 5개 안에 정확히 맞춘 비율)
            rank_1, rank5 = do_inference(cfg,
                 model,
                 val_loader,
                 num_query)
            
            # 첫 번째 trial인 경우 결과를 초기화
            if trial == 0:
                all_rank_1 = rank_1
                all_rank_5 = rank5
            # 이후 trial들은 결과를 누적
            else:
                all_rank_1 = all_rank_1 + rank_1
                all_rank_5 = all_rank_5 + rank5

            # 각 trial의 결과를 로그에 기록
            logger.info("rank_1:{}, rank_5 {} : trial : {}".format(rank_1, rank5, trial))
        
        # 10번의 trial 결과를 평균내어 최종 결과 출력
        logger.info("sum_rank_1:{:.1%}, sum_rank_5 {:.1%}".format(all_rank_1.sum()/10.0, all_rank_5.sum()/10.0))
    else:
       # VehicleID가 아닌 다른 데이터셋(Market-1501, DukeMTMC, MSMT17 등)의 경우
       # 한 번만 평가 수행
       do_inference(cfg,
                 model,
                 val_loader,
                 num_query)

